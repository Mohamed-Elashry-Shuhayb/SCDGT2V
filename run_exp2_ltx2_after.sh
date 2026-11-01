#!/bin/bash
# Runs LTX-2 after the Wan queue finishes. Resume logic makes re-runs safe.
cd /home/tahaluf/Desktop/Elashry/scdg_t2v
source venv/bin/activate

echo "[ltx2-queue] waiting for Wan queue to finish..."
while pgrep -f "run_exp2_wan_queue.sh" >/dev/null || pgrep -f "python3 exp2_local_ab_wan.py" >/dev/null; do sleep 60; done
echo "[ltx2-queue] Wan queue done. Starting LTX-2..."

python3 exp2_local_ab_ltx2.py > exp2_ltx2.log 2>&1
echo "[ltx2-queue] LTX-2 complete (mp4: $(ls exp2_outputs/LTX-2/*.mp4 2>/dev/null | wc -l))"
