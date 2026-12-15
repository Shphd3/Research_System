#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
base="$src/../1204_independent_qk"
run=/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk
attempt="${1:-01}"
dst="$run/release_$attempt"
mkdir "$dst"
cp "$base"/*.py "$dst"
cp "$src"/{config.json,detail_attention.py,detail_model.py,run_detail.py,paired_readout.py,verify_detail.py,verify_frozen_eval.py,worker_detail.py,worker_detail.sh} "$dst"
(cd "$dst" && sha256sum -- *.py *.json *.sh) >"$run/receipts/release_$attempt.sha256"
