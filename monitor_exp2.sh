#!/bin/bash
# Monitor EXP2 progress

while true; do
  echo "=== EXP2 Monitor === $(date '+%H:%M:%S')"
  
  # Check if process is running
  if ! pgrep -f "exp2_local_ab_cogvideox.py" > /dev/null; then
    echo "⚠️  Process not running!"
    break
  fi
  
  # Count videos generated
  VIDEO_COUNT=$(find ~/Desktop/Elashry/scdg_t2v/exp2_outputs/CogVideoX_5B -name "*.mp4" 2>/dev/null | wc -l)
  echo "Videos generated: $VIDEO_COUNT/24"
  
  # Show last progress line
  if [ -f ~/Desktop/Elashry/scdg_t2v/exp2_cogvideox.log ]; then
    echo "Latest progress:"
    tail -3 ~/Desktop/Elashry/scdg_t2v/exp2_cogvideox.log | grep -E "\[|%" | tail -1
  fi
  
  # GPU status
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | xargs -I {} echo "GPU Memory Used: {} MB"
  
  echo ""
  sleep 30
done
