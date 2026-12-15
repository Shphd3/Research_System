"""Shared paths for one frozen Qwen-Scope measurement."""
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[3]
RUN = Path('/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters')
PANEL = RUN.parent / '1204_attention_cluster_hypothesis'
RECORD = ROOT / 'research/small-model-moe/main/explore/1204_qwen35_l14_qwenscope_clusters'
FIGURES = RECORD / 'figures'
PRIOR = CODE.parent/'1203_qwen_representation_hypothesis'
TEMPLATE = RECORD.parent/'1204_attention_cluster_hypothesis/figures/sae_cluster_paper_figures/render.py'
N_FEATURES = 32768
N_POS = 64
GROUPS = (8, 32)
