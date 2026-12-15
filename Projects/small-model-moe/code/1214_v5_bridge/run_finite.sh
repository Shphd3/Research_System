set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
dst=$WORK/$1
mkdir "$dst"
python - "$WORK/stats2/a0_avg.csv" > "$dst/values.txt" <<'PY'
import csv,sys
data={(r['objective'],r['ref'],r['block']):r['estimate'] for r in csv.DictReader(open(sys.argv[1])) if r['mode']=='event' and r['relation']=='all'}
print(data['nll','qa','QKV'],*[data['margin','copy',b] for b in 'QKV'])
PY
sha256sum "$SRC/finite.cpp" "$SRC/run_finite.sh" "$dst/values.txt" "$WORK/stats2/a0_avg.csv" > "$dst/inputs.sha256"
g++ --version > "$dst/compiler.txt"
g++ -O3 -fno-math-errno -fno-trapping-math -march=native -std=c++17 -fopenmp "$SRC/finite.cpp" -o "$dst/effective"
OMP_NUM_THREADS=${5:-5} "$dst/effective" "$dst" "$2" "$3" "$4" "$dst/values.txt"
