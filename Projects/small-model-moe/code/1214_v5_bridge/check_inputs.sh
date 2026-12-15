set -eu
root=/data/250010109/MoE_Router/experiments/1214_v5_bridge
older=(--asset checkpoint_a0_baseline_19b_20261210 --asset checkpoint_moe_baseline_exact_500m_20261031)
if [[ $1 == replay* ]]; then older=(); fi
python tools/check_assets.py --strict --asset data_common_tail_popqa_pair_panel_e01_20261210 --asset analysis_common_tail_v1_e01_20261210 --asset analysis_e01_evidence_gradient_20261214 --asset tokenizer_qwen3_0p6b_base_official_a5 --asset model_qwen3_0p6b_base_official_a5 --asset model_qwen3_8b_base_shared_20261210 --asset checkpoint_a0_baseline_37b_20261210 "${older[@]}" --output "$root/inputs/$1.json"
