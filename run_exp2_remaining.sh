#!/bin/bash
# Single master runner: all remaining EXP2 models, sequentially, resume-safe.
cd /home/tahaluf/Desktop/Elashry/scdg_t2v
source venv/bin/activate

for KEY in 2.1-1.3B 2.2-TI2V-5B 2.2-A14B; do
    echo "[master] ==== WAN_MODEL=$KEY ===="
    WAN_MODEL=$KEY python3 exp2_local_ab_wan.py > "exp2_wan_${KEY}.log" 2>&1
    echo "[master] finished Wan $KEY (mp4: $(ls exp2_outputs/Wan${KEY}/*.mp4 2>/dev/null | wc -l))"
done

echo "[master] ==== LTX-2 ===="
python3 exp2_local_ab_ltx2.py > exp2_ltx2.log 2>&1
echo "[master] finished LTX-2 (mp4: $(ls exp2_outputs/LTX-2/*.mp4 2>/dev/null | wc -l))"
echo "[master] ALL REMAINING MODELS COMPLETE"
