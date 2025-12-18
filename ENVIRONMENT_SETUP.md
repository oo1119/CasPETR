# CasPETR Environment Setup

## Requirements
- Python 3.8
- PyTorch 1.9.0 + CUDA 11.1
- mmcv-full 1.6.0
- mmdet 2.28.2
- mmdet3d 1.0.0rc6

## Quick Installation

### 1. Create Conda Environment
```bash
conda create -n streampetr python=3.8 -y
conda activate streampetr
```

### 2. Install PyTorch
```bash
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
```

### 3. Install mmcv-full
```bash
pip install mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
```

### 4. Install mmdet and mmdet3d
```bash
pip install mmdet==2.28.2
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
git checkout v1.0.0rc6
pip install -e .
cd ..
```

### 5. Install Other Dependencies
```bash
pip install -r requirements.txt
```

### 6. Install Flash Attention (Optional, for faster training)
```bash
pip install flash-attn==0.2.2
```

## Dataset Setup

### nuScenes Dataset
1. Download nuScenes from https://www.nuscenes.org/download
2. Organize the data structure:
```
data/
└── nuscenes/
    ├── maps/
    ├── samples/
    ├── sweeps/
    ├── v1.0-trainval/
    └── v1.0-test/
```

3. Generate info files:
```bash
python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data/nuscenes --extra-tag nuscenes
```

## Training

### CasPETR Training (GPU 2,3)
```bash
conda activate streampetr
cd /path/to/CasPETR
CUDA_VISIBLE_DEVICES=2,3 ./tools/dist_train.sh work_dirs/caspetr_fixed_gpu23/caspetr_fixed_gpu23.py 2
```

### Monitoring
```bash
./MONITOR_CASPETR_FIXED.sh
# Or with auto-refresh:
watch -n 10 ./MONITOR_CASPETR_FIXED.sh
```

## Hardware Requirements
- GPU: NVIDIA GPU with at least 16GB VRAM (Tested on TITAN RTX 24GB)
- RAM: 32GB+ recommended
- Storage: 500GB+ for nuScenes dataset
