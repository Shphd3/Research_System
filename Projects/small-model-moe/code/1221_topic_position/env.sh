C=Projects/small-model-moe/code
U=$C/1221_topic_position
L=research/small-model-moe/main/explore/1221_topic_position
A=research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md
D=daily_research_reports/1221/topic_position
R=/data/250010109/MoE_Router/experiments
export OUT=$R/1221_topic_position W=$R/1219_v6_long/reserved384c B=$R/1219_loop TD=.research/runtime/1220_kv/data
export PYTHONPATH=$PWD/$C/1221_link:$PWD/$C/1220_relation:$PWD/$C/1220_kv:$PWD/$C/1219_loop:$PWD/.research/runtime/1219_value_test/deps:$R/1205_looped_layer_exp1/input/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
