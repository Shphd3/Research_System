set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python tools/check_assets.py --strict --asset analysis_e08_finite_v5_20261214 --output "$WORK/inputs/$1.json"
d="$WORK/$1"
mkdir "$d"
sha256sum "$SRC"/{finite.cpp,attribution.cpp,attribution.py,run_attr.sh} > "$d/inputs.sha256"
g++ -O3 -fno-math-errno -fno-trapping-math -march=native -std=c++17 -fopenmp "$SRC/attribution.cpp" -o "$d/scores"
OMP_NUM_THREADS=5 "$d/scores" "$d"
python "$SRC/attribution.py" "$1"
