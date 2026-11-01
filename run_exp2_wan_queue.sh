#!/bin/bash
# Orchestrates the Wan model A/B runs sequentially after Mochi finishes.
# Each run has resume logic (skips existing mp4s), so re-running is safe.
cd /home/tahaluf/Desktop/Elashry/scdg_t2v
source venv/bin/activate

echo "[queue] waiting for Mochi to finish..."
while pgrep -f "python3 exp2_local_ab_mochi" >/dev/null; do sleep 60; done
echo "[queue] Mochi done. Starting Wan runs..."

for KEY in 2.1-1.3B 2.2-TI2V-5B 2.2-A14B; do
    echo "==================== WAN_MODEL=$KEY ===================="
    WAN_MODEL=$KEY python3 exp2_local_ab_wan.py > "exp2_wan_${KEY}.log" 2>&1
    echo "[queue] finished $KEY (mp4: $(ls exp2_outputs/Wan${KEY}/*.mp4 2>/dev/null | wc -l))"
done

echo "[queue] ALL WAN RUNS COMPLETE"
