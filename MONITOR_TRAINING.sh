#!/bin/bash

# Training Monitor Script - CasPETR vs Baseline
# Shows current training status, GPU usage, and latest logs

CASPETR_DIR="work_dirs/caspetr_2gpu_gpu23"
BASELINE_DIR="work_dirs/baseline_2gpu_gpu23"

clear
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║           StreamPETR Training Monitor                        ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# GPU Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 GPU Status"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
  awk -F', ' '{printf "GPU %s: %s | Util: %3s%% | Mem: %5s/%5s MB | Temp: %2s°C\n", $1, $2, $3, $4, $5, $6}'
echo ""

# Training Process Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔄 Training Processes"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
TRAINING_PROCS=$(ps aux | grep -E "python.*train\.py" | grep -v grep)
if [ -z "$TRAINING_PROCS" ]; then
    echo "❌ No training processes running"
else
    echo "$TRAINING_PROCS" | awk '{printf "PID: %s | CPU: %3s%% | MEM: %4s%% | %s\n", $2, $3, $4, $11}'
fi
echo ""

# CasPETR Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔬 CasPETR Training (GPU 2,3)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -d "$CASPETR_DIR" ]; then
    # Latest checkpoint
    LATEST_CKPT=$(ls -t $CASPETR_DIR/*.pth 2>/dev/null | grep -v latest | head -1)
    if [ ! -z "$LATEST_CKPT" ]; then
        CKPT_NAME=$(basename $LATEST_CKPT)
        CKPT_TIME=$(stat -c %y "$LATEST_CKPT" | cut -d'.' -f1)
        echo "📦 Latest Checkpoint: $CKPT_NAME"
        echo "   Saved at: $CKPT_TIME"
    else
        echo "📦 No checkpoints yet"
    fi
    
    # Latest log entry
    LATEST_LOG=$(ls -t $CASPETR_DIR/*.log 2>/dev/null | head -1)
    if [ ! -z "$LATEST_LOG" ]; then
        echo ""
        echo "📄 Latest Training Log (last 3 iterations):"
        grep "Iter \[" "$LATEST_LOG" | tail -3 | while read line; do
            # Extract key info
            ITER=$(echo "$line" | grep -oP 'Iter \[\K[0-9]+')
            LR=$(echo "$line" | grep -oP 'lr: \K[0-9.e-]+')
            ETA=$(echo "$line" | grep -oP 'eta: \K[^,]+')
            LOSS=$(echo "$line" | grep -oP 'loss: \K[0-9.]+')
            echo "   Iter $ITER | LR: $LR | Loss: $LOSS | ETA: $ETA"
        done
    else
        echo ""
        echo "📄 No log files yet"
    fi
else
    echo "❌ CasPETR directory not found"
fi
echo ""

# Baseline Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 Baseline Training (Completed)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -d "$BASELINE_DIR" ]; then
    # Latest checkpoint
    LATEST_CKPT=$(ls -t $BASELINE_DIR/*.pth 2>/dev/null | grep -v latest | head -1)
    if [ ! -z "$LATEST_CKPT" ]; then
        CKPT_NAME=$(basename $LATEST_CKPT)
        CKPT_TIME=$(stat -c %y "$LATEST_CKPT" | cut -d'.' -f1)
        echo "📦 Latest Checkpoint: $CKPT_NAME (iter 139,000)"
        echo "   Saved at: $CKPT_TIME"
        echo "   Progress: 41.2% (139,000/337,560)"
    fi
else
    echo "❌ Baseline directory not found"
fi
echo ""

# Summary
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📈 Training Summary"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Target: 337,560 iterations (24 epochs)"
echo "Checkpoint interval: Every 500 iterations"
echo ""
echo "Baseline:  139,000 / 337,560 (41.2%) ✓ Interrupted"
if [ -d "$CASPETR_DIR" ] && [ ! -z "$LATEST_LOG" ]; then
    CURRENT_ITER=$(grep "Iter \[" "$LATEST_LOG" | tail -1 | grep -oP 'Iter \[\K[0-9]+')
    if [ ! -z "$CURRENT_ITER" ]; then
        PROGRESS=$(echo "scale=1; $CURRENT_ITER * 100 / 337560" | bc)
        echo "CasPETR:   $CURRENT_ITER / 337,560 ($PROGRESS%) 🔄 Running"
    fi
fi
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "💡 Tip: Run 'watch -n 10 ./MONITOR_TRAINING.sh' for auto-refresh every 10s"

