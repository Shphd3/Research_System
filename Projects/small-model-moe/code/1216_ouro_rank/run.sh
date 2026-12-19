#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$OROOT/../../../.."
dest="${1:-scan}"
test ! -e "$OURO_DATA/$dest"
python tools/check_assets.py --catalog "$OROOT/assets.json" --strict --asset ouro_14b_574fa66 --asset ouro_14b_tokenizer_574fa66 --asset dclm_raw_global10_local9_00000_1205 | tee "$OURO_DATA/$dest-access.log"
python "$OROOT/inputs.py"
python "$OROOT/factor.py" > "$OURO_DATA/$dest-factors.log"
python "$OROOT/test_stats.py"
python "$OROOT/measure.py" --run "$dest" > "$OURO_DATA/$dest.log" 2>&1 &
gpu=$!
until test -f "$OURO_DATA/$dest/sites.json"; do
    if ! kill -0 "$gpu" 2>/dev/null; then wait "$gpu"; exit 1; fi
    sleep 2
done
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python "$OROOT/representations.py" "$dest" >"$OURO_DATA/$dest-cov.log" 2>&1 &
cpu=$!
wait "$gpu"
wait "$cpu"
python "$OROOT/reduce.py" "$dest" | tee "$OURO_DATA/$dest-table.log"
