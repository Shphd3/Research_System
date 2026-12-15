#!/usr/bin/env bash
set -euo pipefail

code_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
experiments=/data/250010109/MoE_Router/experiments
out_dir="${CONDITIONAL_CAPACITY_OUT:-$experiments/1129_narrow896_shared_fine}"
a0_vendor="$code_dir/narrow_residual_moe/vendor"
hd4="$experiments/1113_hd4/variants/e16_v2"
hf_packages=/data/250010109/dependency_packages/hf_transformers_qwen3

export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$out_dir/representation" "$out_dir/synthetic" "$out_dir/evidence"

case "${1:-}" in
    synthetic)
        python "$code_dir/conditional_capacity_synthetic.py" --out "$out_dir/synthetic"
        exec python "$code_dir/conditional_capacity_mixed.py" --out "$out_dir/synthetic"
        ;;
    width-budget)
        exec python "$code_dir/conditional_capacity_width_budget.py" --out "$out_dir/synthetic/width_budget"
        ;;
    historical-2b)
        exec python "$code_dir/conditional_capacity_frozen_routing.py" --out "$out_dir/representation"
        ;;
    e16)
        exec python "$code_dir/conditional_capacity_e16.py" --out "$out_dir/representation"
        ;;
    e16-routing)
        exec python "$code_dir/conditional_capacity_e16_routing.py" --out "$out_dir/representation"
        ;;
    hd4-root)
        export PYTHONPATH="$hd4:$hd4/vendor:$hf_packages" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
        exec python "$code_dir/conditional_capacity_hd4_native.py" --out "$out_dir/representation"
        ;;
    hd4-confirm)
        export PYTHONPATH="$hd4:$hd4/vendor:$hf_packages" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_hd4_native.py" --out "$out_dir/representation" \
            --confirm-from "$out_dir/representation/hd4_native_frozen_positions.json"
        ;;
    a0-two-hop)
        export PYTHONPATH="$a0_vendor:$hf_packages" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_a0_task.py" --out "$out_dir/representation"
        ;;
    a0-teacher-tail)
        export PYTHONPATH="$a0_vendor:$hd4:$hf_packages" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_teacher_task.py" --out "$out_dir/representation"
        ;;
    a0-projection)
        export PYTHONPATH="$a0_vendor" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_a0_projection.py" --out "$out_dir/representation"
        ;;
    a0-projection-scale)
        export PYTHONPATH="$a0_vendor" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_a0_projection.py" --out "$out_dir/representation" --scale-controls
        ;;
    candidate-routes)
        export PYTHONPATH="$a0_vendor" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python "$code_dir/conditional_capacity_candidate_routes.py" --checkpoint "${2:?checkpoint directory required}" --out "$out_dir/representation"
        ;;
    report)
        exec python "$code_dir/render_conditional_capacity.py" --experiment "$out_dir"
        ;;
    *)
        echo 'usage: replay_conditional_capacity_cpu.sh {synthetic|width-budget|historical-2b|e16|e16-routing|hd4-root|hd4-confirm|a0-two-hop|a0-teacher-tail|a0-projection|a0-projection-scale|candidate-routes CHECKPOINT_DIR|report}' >&2
        exit 2
        ;;
esac
