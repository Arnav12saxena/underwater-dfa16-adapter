#!/usr/bin/env bash
# Interleaved ROS 2 latency test: 5 rounds, the three modes in a RANDOM order each round, 200 frames per run.
# Same commands as run_all_modes.sh. Copies each run's summary so that nothing is overwritten.
# Usage: RATE=5.0 ./run_interleaved.sh     (RATE is the publisher rate in Hz; see the note below)
RATE=${RATE:-5.0}
source ~/uw_env/bin/activate
source /opt/ros/humble/setup.bash
cd "$(dirname "$0")"
mkdir -p ~/uw_ws/logs/rounds
for R in 1 2 3 4 5; do
  for MODE in $(shuf -e detector_only enhancer enhancer_adapter); do
    python -m uw_perception.image_publisher --ros-args -p image_dir:=$HOME/uw_ws/assets/test_images -p rate_hz:=$RATE &
    PUB=$!
    python -m uw_perception.perception_node --ros-args -p mode:=$MODE -p max_frames:=200
    kill $PUB 2>/dev/null || true
    wait $PUB 2>/dev/null || true
    cp ~/uw_ws/logs/summary_$MODE.json ~/uw_ws/logs/rounds/r${R}_${MODE}.json
    echo "round $R mode $MODE done"
  done
done
python - <<'PY'
import json, glob, os, collections, statistics as st
d = collections.defaultdict(dict)
for p in sorted(glob.glob(os.path.expanduser("~/uw_ws/logs/rounds/r*_*.json"))):
    r, mode = os.path.basename(p)[:-5].split("_", 1)
    d[mode][r] = json.load(open(p))
print("mode               mean of round means (ms)   std    n_rounds")
for m in ("detector_only", "enhancer", "enhancer_adapter"):
    v = [x["total_mean_ms"] for x in d[m].values()]
    print(f"{m:18s} {st.mean(v):8.1f} {st.pstdev(v):12.1f} {len(v):6d}")
print("per round, enhancer_adapter minus enhancer (ms):")
for r in sorted(d["enhancer"]):
    if r in d["enhancer_adapter"]:
        print(" ", r, round(d["enhancer_adapter"][r]["total_mean_ms"] - d["enhancer"][r]["total_mean_ms"], 1))
PY
