# ------------------------------------------------------------------------
# Copyright (c) 2025 CasPETR Authors. All Rights Reserved.
# ------------------------------------------------------------------------
# Camera Selection Module for CasPETR
# Implements Algorithm 1 from the paper (with gradient-friendly improvements)
# ------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class CameraSelector(nn.Module):
    """
    Camera-Aware Sparse Attention: Camera Selection Module

    Given a 3D reference point and camera parameters, this module:
    1. Projects the 3D point onto all camera planes
    2. Identifies the "Center Camera" where the projection is closest to image center
    3. Selects 3 views: center camera + neighboring cameras (±1)

    This reduces cross-attention computational cost by 50% (from 6 views to 3 views).
    """

    def __init__(self, num_cameras=6, use_gumbel_softmax=True, temperature=1.0):
        super(CameraSelector, self).__init__()
        self.num_cameras = num_cameras
        self.use_gumbel_softmax = use_gumbel_softmax
        self.register_buffer('temperature', torch.tensor(temperature))
        self.register_buffer('global_step', torch.tensor(0))
        self.register_buffer('warmup_iters', torch.tensor(5000))  # Warm-up period
        
        # Statistics for monitoring
        self.register_buffer('camera_selection_counts', torch.zeros(num_cameras))
        self.register_buffer('fallback_count', torch.tensor(0))
        self.register_buffer('total_queries', torch.tensor(0))

    def project_3d_to_2d(self, points_3d, lidar2img):
        """
        Project 3D points to 2D image planes using lidar2img transformation.

        Args:
            points_3d: (B, N_query, 3) - 3D reference points in ego-vehicle/lidar coordinates
            lidar2img: (B, N_cam, 4, 4) - Full transformation matrix from lidar to image

        Returns:
            points_2d: (B, N_query, N_cam, 2) - Projected 2D coordinates (u, v)
            depths: (B, N_query, N_cam) - Depth values (z in camera frame)
        """
        B, N_query, _ = points_3d.shape
        N_cam = lidar2img.shape[1]

        # Convert 3D points to homogeneous coordinates: (B, N_query, 4)
        points_3d_homo = torch.cat([
            points_3d,
            torch.ones(B, N_query, 1, device=points_3d.device)
        ], dim=-1)

        # Expand for all cameras: (B, N_query, N_cam, 4)
        points_3d_homo = points_3d_homo.unsqueeze(2).expand(B, N_query, N_cam, 4)

        # Apply lidar2img transformation: (B, N_cam, 4, 4) @ (B, N_query, N_cam, 4, 1)
        lidar2img_expanded = lidar2img.unsqueeze(1).expand(B, N_query, N_cam, 4, 4)
        points_img = torch.matmul(
            lidar2img_expanded,
            points_3d_homo.unsqueeze(-1)
        ).squeeze(-1)  # (B, N_query, N_cam, 4)

        # Extract depth (z coordinate in camera frame)
        depths = points_img[..., 2]  # (B, N_query, N_cam)

        # Normalize by depth: [u, v, 1] = [x/z, y/z, 1]
        # Avoid division by zero
        depths_safe = depths.clamp(min=1e-6)
        points_2d = points_img[..., :2] / depths_safe.unsqueeze(-1)  # (B, N_query, N_cam, 2)

        return points_2d, depths

    def select_cameras_for_queries(self, reference_points, lidar2img, img_shape):
        """
        Algorithm 1: Camera Selection Logic for CasCA

        Args:
            reference_points: (B, N_query, 3) - 3D reference points
            lidar2img: (B, N_cam, 4, 4) - Lidar to image transformation matrices
            img_shape: (H, W) - Image dimensions

        Returns:
            selected_views: (B, N_query, 3) - Indices of selected cameras for each query
        """
        B, N_query, _ = reference_points.shape
        H, W = img_shape
        device = reference_points.device

        # Step 1: Project 3D points to all camera planes
        points_2d, depths = self.project_3d_to_2d(reference_points, lidar2img)
        # points_2d: (B, N_query, N_cam, 2), depths: (B, N_query, N_cam)

        # Step 2: Build candidate set Ccand
        # Check if projection is within image bounds and depth > 0
        u, v = points_2d[..., 0], points_2d[..., 1]
        valid_u = (u >= 0) & (u < W)
        valid_v = (v >= 0) & (v < H)
        valid_depth = depths > 0
        valid_mask = valid_u & valid_v & valid_depth  # (B, N_query, N_cam)

        # Step 3: Find center camera (closest to image center)
        img_center = torch.tensor([W / 2.0, H / 2.0], device=device)
        dist_to_center = torch.norm(
            points_2d - img_center.view(1, 1, 1, 2),
            dim=-1
        )  # (B, N_query, N_cam)

        # Mask out invalid cameras with large distance
        dist_to_center = torch.where(
            valid_mask,
            dist_to_center,
            torch.tensor(float('inf'), device=device)
        )

        # Get center camera index with Gumbel-Softmax for gradient flow
        if self.use_gumbel_softmax and self.training:
            # Convert distance to logits (negative distance = higher probability)
            logits = -dist_to_center / self.temperature
            # Replace inf with very negative value for softmax
            logits = torch.where(
                torch.isinf(logits),
                torch.tensor(-1e10, device=device),
                logits
            )
            # Gumbel-Softmax for differentiable sampling
            soft_weights = F.gumbel_softmax(logits, tau=self.temperature.item(), hard=False)
            center_cam_idx = soft_weights.argmax(dim=-1)  # (B, N_query)
        else:
            center_cam_idx = torch.argmin(dist_to_center, dim=-1)  # (B, N_query)

        # Step 4: Select 3 views: (center - 1) % N, center, (center + 1) % N
        left_cam_idx = (center_cam_idx - 1) % self.num_cameras
        right_cam_idx = (center_cam_idx + 1) % self.num_cameras

        selected_views = torch.stack([
            left_cam_idx,
            center_cam_idx,
            right_cam_idx
        ], dim=-1)  # (B, N_query, 3)

        # Step 5: Fallback - if no valid candidate, use all cameras
        # Check if center_cam has valid projection
        has_valid_candidate = torch.gather(
            valid_mask,
            dim=2,
            index=center_cam_idx.unsqueeze(-1)
        ).squeeze(-1)  # (B, N_query)

        # Update statistics for monitoring
        if self.training:
            with torch.no_grad():
                # Count camera selections
                for cam_id in range(self.num_cameras):
                    self.camera_selection_counts[cam_id] += (center_cam_idx == cam_id).sum().float()
                
                # Count fallback cases
                self.fallback_count += (~has_valid_candidate).sum().float()
                self.total_queries += B * N_query
                
                # Log statistics periodically
                if self.global_step % 500 == 0 and self.global_step > 0:
                    total = self.camera_selection_counts.sum()
                    if total > 0:
                        cam_dist = self.camera_selection_counts / total * 100
                        fallback_rate = self.fallback_count / max(self.total_queries, 1) * 100
                        logger.info(f"[CasPETR Step {self.global_step.item()}] "
                                   f"Camera distribution: {cam_dist.tolist()}, "
                                   f"Fallback rate: {fallback_rate.item():.2f}%")
                
                self.global_step += 1

        return selected_views, has_valid_candidate

    def forward(self, reference_points, camera_params, img_metas):
        """
        Forward pass for camera selection.

        Args:
            reference_points: (B, N_query, 3) - 3D reference points
            camera_params: dict containing 'lidar2img'
            img_metas: list of dict containing image metadata

        Returns:
            selected_views: (B, N_query, 3) - Selected camera indices
            valid_flags: (B, N_query) - Whether query has valid projection
        """
        lidar2img = camera_params['lidar2img']  # (B, N_cam, 4, 4)

        # Get image shape from img_metas
        img_shape = img_metas[0]['img_shape'][0][:2]  # (H, W)

        selected_views, valid_flags = self.select_cameras_for_queries(
            reference_points, lidar2img, img_shape
        )

        return selected_views, valid_flags
