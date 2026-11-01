#!/bin/bash
set -e

# Kill any lingering processes
killall -9 python3 python 2>/dev/null || true
sleep 1

# Clear GPU
python3 -c "import torch; torch.cuda.empty_cache(); print('GPU cleared')"

# Start experiment with output capture
echo "Starting EXP2 with PNG frame saving..."
rm -rf exp2_outputs/CogVideoX_5B/*

python3 exp2_local_ab_cogvideox.py 2>&1 | tee exp2_cogvideox.log

# Final cleanup
echo "Experiment complete"
