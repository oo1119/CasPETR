#!/bin/bash

# Training Monitor Script - CasPETR Fixed (GPU 2,3)
# Shows current training status, GPU usage, and latest logs

CASPETR_DIR="work_dirs/caspetr_fixed_gpu23"

clear
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         CasPETR Fixed Training Monitor                       ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# GPU Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 GPU Status (GPU 2,3)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
  awk -F', ' 'NR==3 || NR==4 {printf "GPU %s: Util: %3s%% | Mem: %5s/%5s MB | Temp: %2s°C\n", $1, $3, $4, $5, $6}'
echo ""

# Training Process Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔄 Training Processes"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
TRAINING_PROCS=$(ps aux | grep -E "python.*train" | grep -v grep | head -2)
if [ -z "$TRAINING_PROCS" ]; then
    echo "❌ No training processes running"
else
    echo "✅ Training is running"
    echo "$TRAINING_PROCS" | awk '{printf "   PID: %s | CPU: %3s%% | MEM: %4s%%\n", $2, $3, $4}'
fi
echo ""

# CasPETR Status
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔬 CasPETR Fixed Training Status"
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
        echo "📄 Latest Training Log (last 5 iterations):"
        grep "Iter \[" "$LATEST_LOG" | tail -5 | while read line; do
            # Extract key info
            ITER=$(echo "$line" | grep -oP 'Iter \[\K[0-9]+')
            LR=$(echo "$line" | grep -oP 'lr: \K[0-9.e-]+')
            ETA=$(echo "$line" | grep -oP 'eta: \K[^,]+')
            LOSS=$(echo "$line" | grep -oP 'loss: \K[0-9.]+')
            GRAD=$(echo "$line" | grep -oP 'grad_norm: \K[0-9.]+')
            printf "   Iter %6s | LR: %s | Loss: %7s | Grad: %7s | ETA: %s\n" "$ITER" "$LR" "$LOSS" "$GRAD" "$ETA"
        done
    else
        echo ""
        echo "📄 No log files yet"
    fi
else
    echo "❌ CasPETR directory not found"
fi
echo ""

# Progress Summary
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📈 Training Progress"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -d "$CASPETR_DIR" ] && [ ! -z "$LATEST_LOG" ]; then
    CURRENT_ITER=$(grep "Iter \[" "$LATEST_LOG" | tail -1 | grep -oP 'Iter \[\K[0-9]+')
    if [ ! -z "$CURRENT_ITER" ]; then
        PROGRESS=$(echo "scale=1; $CURRENT_ITER * 100 / 337560" | bc)
        TOTAL_ITER=337560
        
        # Progress bar
        BAR_WIDTH=30
        FILLED=$(echo "scale=0; $CURRENT_ITER * $BAR_WIDTH / $TOTAL_ITER" | bc)
        EMPTY=$((BAR_WIDTH - FILLED))
        
        printf "   ["
        for ((i=0; i<FILLED; i++)); do printf "█"; done
        for ((i=0; i<EMPTY; i++)); do printf "░"; done
        printf "] %s%%\n" "$PROGRESS"
        
        echo ""
        echo "   Current:  $CURRENT_ITER / $TOTAL_ITER iterations"
        echo "   Warmup:   5000 iterations (baseline mode) → CasPETR mode"
        
        if [ "$CURRENT_ITER" -ge 5000 ]; then
            echo "   Mode:     ✅ CasPETR active (after 5000 iter)"
        else
            echo "   Mode:     ⏳ Warmup phase (baseline mode until 5000 iter)"
        fi
    fi
fi
echo ""

# Loss Trend
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📉 Loss Trend (every 1000 iter)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ ! -z "$LATEST_LOG" ]; then
    grep "Iter \[" "$LATEST_LOG" | grep -E "Iter \[[0-9]+000/" | tail -10 | while read line; do
        ITER=$(echo "$line" | grep -oP 'Iter \[\K[0-9]+')
        LOSS=$(echo "$line" | grep -oP 'loss: \K[0-9.]+')
        printf "   Iter %6s: Loss = %s\n" "$ITER" "$LOSS"
    done
fi
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "💡 Tip: Run 'watch -n 10 ./MONITOR_CASPETR_FIXED.sh' for auto-refresh"
echo ""
