source Projects/small-model-moe/code/1221_when/env.sh
U=$C/1221_loopstudy
O=/data/250010109/MoE_Router/experiments/1221_loopstudy
L=research/small-model-moe/main/explore/1221_loopstudy
D=daily_research_reports/1221/loopstudy
Z=.research/runtime/1221_loopstudy
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PYTHONPATH:/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/input/python"
