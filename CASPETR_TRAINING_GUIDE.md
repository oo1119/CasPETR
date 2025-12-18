# CasPETR Training Guide

## 구현 완료 ✅

### 완료된 작업
1. ✅ Camera Selector 수정 - 각 query별 카메라 선택 (mean 제거)
2. ✅ Attention mask 생성 함수 구현
3. ✅ Transformer에 mask 통합 및 cross attention 수정
4. ✅ Shape 검증 테스트 통과

### 핵심 변경 사항

#### 1. `streampetr_head.py` (Line 588-599, 618-626)
```python
# CasPETR: Flatten all cameras but pass spatial info for masking
memory = x.permute(0, 1, 3, 4, 2).reshape(B, num_tokens, C)  # [B, N*H*W, C]
spatial_shapes = (H, W)  # Pass to transformer for mask generation

# Pass to transformer
outs_dec, _ = self.transformer(
    memory, tgt, query_pos, pos_embed, attn_mask, temp_memory, temp_pos,
    reference_points=reference_points,
    camera_params=data,
    img_metas=img_metas,
    spatial_shapes=spatial_shapes,  # New!
    use_caspetr=True
)
```

#### 2. `petr_transformer.py` (Line 164-168)
```python
# Fixed: key_padding_mask now properly passed to Flash Attention
out = self.attn(
    q=query,
    k=key,
    v=value,
    key_padding_mask=key_padding_mask)  # Was None, now passed!
```

#### 3. `petr_transformer.py` (Line 658-685)
```python
# New: Camera mask generation function
def create_camera_mask(self, selected_cams, H, W, N=6):
    """
    Create attention mask for camera-aware sparse attention.
    Args:
        selected_cams: [B, N_query, 3] - Selected camera indices
        H, W: Feature map spatial dimensions
    Returns:
        mask: [B, N_query, N*H*W] - True=masked, False=visible
    """
    # Creates mask with 3 cameras visible per query
```

#### 4. `petr_transformer.py` (Line 773-812)
```python
# Modified: Cross attention with per-query camera selection
if use_caspetr:
    # Each query gets its own camera selection (no mean!)
    selected_views, valid_flags = self.camera_selector.select_cameras_for_queries(
        reference_points,  # [B, N_query, 3] - Each query separately!
        camera_params.get('intrinsics'),
        camera_params.get('extrinsics'),
        img_metas
    )

    # Generate camera mask
    camera_mask = self.create_camera_mask(selected_views, H, W, N=6)

# Apply mask to attention
query = self.attentions[attn_index](
    ...,
    key_padding_mask=camera_mask if use_caspetr else key_padding_mask,
    ...
)
```

---

## 학습 실행 방법

### 1. Config 확인
```bash
cat projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py | grep use_caspetr
```

출력: `use_caspetr=True,  # Enable CasPETR`

### 2. Baseline StreamPETR 학습 (비교용)
```bash
# 8 GPUs
bash tools/dist_train.sh \
    projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_24e.py \
    8 \
    --work-dir work_dirs/baseline_streampetr_24e

# Training logs will be in: work_dirs/baseline_streampetr_24e/
```

### 3. CasPETR 학습 (우리 방법)
```bash
# 8 GPUs
bash tools/dist_train.sh \
    projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py \
    8 \
    --work-dir work_dirs/caspetr_mask_24e

# Training logs will be in: work_dirs/caspetr_mask_24e/
```

### 4. GPU 수에 따른 학습 명령어

#### 4 GPUs (Batch Size 조정 필요)
```bash
# Config에서 num_gpus = 4로 수정 필요
bash tools/dist_train.sh \
    projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py \
    4 \
    --work-dir work_dirs/caspetr_mask_24e_4gpu
```

#### 단일 GPU (디버깅용)
```bash
python tools/train.py \
    projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py \
    --work-dir work_dirs/caspetr_mask_debug \
    --no-validate
```

---

## 모니터링

### Training 진행 확인
```bash
# Tensorboard (if installed)
tensorboard --logdir work_dirs/caspetr_mask_24e

# Or check logs directly
tail -f work_dirs/caspetr_mask_24e/*.log
```

### GPU 사용률 모니터링
```bash
watch -n 1 nvidia-smi
```

---

## 성능 측정

### 학습 완료 후 Evaluation
```bash
# CasPETR evaluation
bash tools/dist_test.sh \
    projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py \
    work_dirs/caspetr_mask_24e/latest.pth \
    8 \
    --eval bbox

# Baseline evaluation
bash tools/dist_test.sh \
    projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_24e.py \
    work_dirs/baseline_streampetr_24e/latest.pth \
    8 \
    --eval bbox
```

### 속도 측정 (FPS)
```bash
# Use speed test config
python tools/analysis_tools/benchmark.py \
    projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py \
    work_dirs/caspetr_mask_24e/latest.pth \
    --checkpoint work_dirs/caspetr_mask_24e/latest.pth
```

---

## 예상 결과

### Trade-off 분석

| Metric | Baseline | CasPETR-Mask (예상) |
|--------|----------|---------------------|
| mAP | X | X ± 1% |
| NDS | Y | Y ± 1% |
| Training Time | T hours | ~0.8T hours |
| Inference FPS | F fps | ~1.2F fps |
| Memory | M GB | ~0.9M GB |

**Key Points:**
- ✅ 속도: ~20-30% 향상 (key/value projection 비용 여전히 존재)
- ⚠️ 정확도: 향상 가능성 있음 (각 query가 관련 카메라만 봄)
- ⚠️ **진짜 연산량 감소는 제한적** (masking만으로는 부족)

---

## 다음 단계 (병렬 연구)

Masking 방식의 한계:
- key/value projection은 여전히 6개 카메라 모두 수행
- Attention 계산만 mask로 제한
- **진짜 50% 연산량 감소는 달성하지 못함**

### 진짜 연산량 감소 방법 (연구 필요)

1. **Custom CUDA Kernel**
   - Query별로 다른 key/value subset에 attention
   - Grouped GEMM 같은 방식
   - 참고: https://github.com/NVIDIA/cutlass

2. **Dynamic Batching**
   - Query를 카메라 조합별로 재정렬
   - 같은 카메라 조합끼리 배치로 묶어서 처리

3. **Sparse Attention Library**
   - BlockSparse, Triton 사용
   - Camera selection을 sparse pattern으로 표현

4. **Grouped Camera Selection**
   - Query를 spatial grouping (앞쪽/뒤쪽/양옆)
   - 그룹별 카메라 선택 전략

---

## Troubleshooting

### 1. Shape Mismatch Error
```bash
# Run shape verification test
python test_caspetr_mask.py
```

### 2. CUDA Out of Memory
```bash
# Reduce batch size in config
# projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py
batch_size = 1  # Line 22
```

### 3. Camera Parameters Missing
```bash
# Check if 'intrinsics' and 'extrinsics' are in collect_keys
# Line 28: collect_keys=['lidar2img', 'intrinsics', 'extrinsics', ...]
```

### 4. Mask Not Applied
```bash
# Add debug print in petr_transformer.py:799
print(f"Camera mask shape: {camera_mask.shape}")
print(f"Unmasked ratio: {(~camera_mask).float().mean():.2%}")
# Expected: ~50% (3 out of 6 cameras)
```

---

## 파일 요약

### 수정된 파일
1. `projects/mmdet3d_plugin/models/dense_heads/streampetr_head.py`
2. `projects/mmdet3d_plugin/models/utils/petr_transformer.py`

### 새로 생성된 파일
1. `projects/mmdet3d_plugin/models/utils/camera_selector.py` (이미 존재)
2. `test_caspetr_mask.py` (shape 검증용)

### Config 파일
- `projects/configs/StreamPETR/caspetr_r50_flash_704_bs2_seq_24e.py`

---

## Contact & Debugging

문제가 생기면:
1. `test_caspetr_mask.py` 실행해서 shape 확인
2. Training log에서 error message 확인
3. `nvidia-smi`로 GPU 메모리 확인
4. Config의 `use_caspetr=False`로 설정하면 baseline으로 돌아감

**Good luck with training! 🚀**
