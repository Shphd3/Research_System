#!/usr/bin/env bash
# From the source directory, OUT must be a fresh directory alongside 1214_v5_bridge.
set -eu
: "${OUT:?Set a NEW path in the execution archive}"
mkdir "$OUT"
export OMP_NUM_THREADS=5
g++ -O3 -fno-math-errno -march=native -fopenmp simulation.cpp -o "$OUT/sim"
mkdir "$OUT"/{dev,dev2,devt,test,global}
python check_moments.py
python grid.py
"$OUT/sim" "$OUT/grid" 121201 3 5000 "$OUT/dev" 0
python refine.py
"$OUT/sim" "$OUT/grid2" 121211 8 5000 "$OUT/dev2" 0
"$OUT/sim" "$OUT/tied" 121211 8 12000 "$OUT/devt" 0
python freeze.py
"$OUT/sim" "$OUT/locked" 121301 32 150000 "$OUT/test" 1
python verify.py > "$OUT/results.txt"
python events.py
export OUT="$OUT/global"
bash global.sh
python verify.py > "$OUT/results.txt"
python events.py
