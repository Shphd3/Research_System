#!/usr/bin/env bash
set -euo pipefail

code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output="${NARROW896_RANK_OUT:-/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/analysis_supervised_rank}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$code/narrow_residual_moe:$code/narrow_residual_moe/vendor:$code"
mode="${1:-}"
case "$mode" in
    capture|fit)
        shift
        if [[ "$mode" == capture ]]; then
            set -- --capture "$@"
        fi
        exec python "$code/conditional_capacity_supervised_rank.py" --out "$output" "$@"
        ;;
    quality)
        exec python "$code/conditional_capacity_equal_quality.py" --out "$output"
        ;;
    figures)
        shift
        exec python "$code/render_narrow896_supervised_rank.py" --run "$output" "$@"
        ;;
    *)
        printf 'Usage: %s {capture|fit|quality|figures} [arguments]\n' "$0" >&2
        exit 2
        ;;
esac
