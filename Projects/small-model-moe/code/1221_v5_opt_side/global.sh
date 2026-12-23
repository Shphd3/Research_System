set -eu
export OMP_NUM_THREADS=5
patch -o "$OUT/simulation.cpp" simulation.cpp < global_cap.patch
(src=$PWD; cd "$OUT"; g++ -I"$src" -O3 -fno-math-errno -march=native -fopenmp -DGLOBAL_CAP simulation.cpp -o sim)
mkdir "$OUT/dev" "$OUT/dev2" "$OUT/test"
python grid.py
# Only the 180 regular arms. The original SGD test uses the V5 group cap.
head -180 "$OUT/grid" > "$OUT/global_grid"
"$OUT/sim" "$OUT/global_grid" 121201 3 5000 "$OUT/dev" 0
mv "$OUT/grid" "$OUT/grid_with_refs"
cp "$OUT/global_grid" "$OUT/grid"
python refine.py
"$OUT/sim" "$OUT/grid2" 121211 8 5000 "$OUT/dev2" 0
python - <<'PY'
from select_grid import out,rank
with (out/'locked').open('x') as f:
    for (o,p),rows in rank('dev2','grid2').items():
        _,_,q,v,t=rows[0]
        print(f'{o}_p{p}',o,0,p,q,v,file=f)
PY
cat "$OUT/locked"
"$OUT/sim" "$OUT/locked" 121301 32 150000 "$OUT/test" 1
