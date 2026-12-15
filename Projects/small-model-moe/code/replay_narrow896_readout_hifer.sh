#!/usr/bin/env bash
set -euo pipefail

code_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
experiments=/data/250010109/MoE_Router/experiments
out_dir="${NARROW896_AUDIT_DIR:-$experiments/1129_narrow896_shared_fine/analysis_readout_hifer}"
vendor="$code_dir/narrow_residual_moe/vendor"
teacher="$experiments/1113_hd4/variants/e16_v2"
hf_packages=/data/250010109/dependency_packages/hf_transformers_qwen3
ckpts="$code_dir/narrow_residual_moe:$vendor:$code_dir"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$out_dir"

case "${1:-}" in
    frequency)
        exec python "$code_dir/plot_narrow896_losses.py"
        ;;
    hifer)
        exec python "$code_dir/conditional_capacity_hifer_layers.py" --out "$out_dir"
        ;;
    domains)
        export PYTHONPATH="$teacher:$teacher/vendor:$hf_packages"
        exec python "$code_dir/conditional_capacity_hifer_domains.py" --out "$out_dir" "${@:2}"
        ;;
    readout)
        export PYTHONPATH="$ckpts"
        exec python "$code_dir/conditional_capacity_readout_refit.py" --out "$out_dir" "${@:2}"
        ;;
    confirm-1b)
        export PYTHONPATH="$ckpts"
        exec python "$code_dir/conditional_capacity_readout_refit.py" --threads 5 --milestones 1000000000 \
            --confirm-milestone 1000000000 --confirm-sequences 96 --out "$out_dir/confirmation"
        ;;
    confirm-3b)
        export PYTHONPATH="$ckpts"
        exec python "$code_dir/conditional_capacity_readout_refit.py" --threads 4 --milestones 3000000000 \
            --confirm-milestone 3000000000 --confirm-sequences 96 --out "$out_dir/confirmation"
        ;;
    audit-confirmation)
        export PYTHONPATH="$ckpts"
        exec python "$code_dir/conditional_capacity_readout_refit.py" --audit-confirmation --out "$out_dir/confirmation" "${@:2}"
        ;;
    figures)
        exec python "$code_dir/render_narrow896_readout_hifer.py" --analysis "$out_dir" "${@:2}"
        ;;
    *)
        printf 'Usage: %s {frequency|hifer|domains|readout|confirm-1b|confirm-3b|audit-confirmation|figures}\n' "$0" >&2
        exit 2
        ;;
esac
