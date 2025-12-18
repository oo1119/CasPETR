_base_ = './stability_test_1gpu.py'

# CasPETR Fixed Training: 2 GPUs (GPU 2,3)
# With warmup, Gumbel-Softmax, and fallback fixes

# Enable CasPETR (Camera-aware Sparse PETR)
use_caspetr = True

# 2 GPU configuration
num_gpus = 2
batch_size = 1  # per GPU
num_iters_per_epoch = 28130 // (num_gpus * batch_size)
num_epochs = 24

# Learning rate scales with total batch size
optimizer = dict(
    type='AdamW',
    lr=2e-4,  # Scaled for 2 GPUs
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.25),
        }),
    weight_decay=0.01)

# More frequent checkpoints for monitoring
checkpoint_config = dict(interval=1000, max_keep_ckpts=20)

# Logging configuration for monitoring loss
log_config = dict(
    interval=50,  # Log every 50 iterations
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')  # For visualization
    ])

# Full training iterations
runner = dict(
    type='IterBasedRunner', 
    max_iters=num_epochs * num_iters_per_epoch  # 337,560 iterations
)

work_dir = 'work_dirs/caspetr_fixed_gpu23'
