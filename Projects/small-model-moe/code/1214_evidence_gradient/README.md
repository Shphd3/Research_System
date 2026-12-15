# 高热度事实与公共预测的分块梯度测量

[问题 08](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [预测、数据定义和结果](../../../../research/small-model-moe/main/explore/1214_evidence_gradient/log.md) · [执行证据](/data/250010109/MoE_Router/experiments/1214_evidence_gradient) · [交互图](../../../../daily_research_reports/1214/evidence-overlap/overlap.html)

这次固定 Qwen3 的原生检查点，反传下一个答案首词元的负对数概率。没有优化器步。原问答和复制共用两条真实段落、目标首词元和输出格式。交换只改段落中的两个答案片段。原任务的候选应互换，复制题中的指令不变。普通续词从相同页面的原句取出。所有行的来源都能按 line 回溯到 E01 panel.jsonl，行号从 1 起。层号与提示位置从 0 起。

## 怎样核查已有结果

在仓库根目录使用本机已有的 Qwen3 依赖。程序不访问网络。

```bash
code=Projects/small-model-moe/code/1214_evidence_gradient
view=daily_research_reports/1214/evidence-overlap
source "$code/env.sh"
python "$code/verify.py" "$view"
```

运行数据保存在执行证据目录的 run1 下。rows.jsonl 中 gid 是层目录内 grams.npz 的零起行号。Q、K、V 各保存一张按题的参数梯度内积表。probes.jsonl 只记录前向。替换行 target_id 保持原候选，用于给出同一方向的分差，expected_id 才是改写后所需的标签。text 只用目标损失，忽略其占位竞争字段。hot_qa 复原 E01 选中的高热度问答，hot_copy 和 wiki_text 使用其相同页面，cold_qa 和 cold_copy 使用低热度拟合页。后缀 _128 指按关系各取前 32 条。_128 只匹配数量，不匹配题目难度。

每层 results 中，overlap.csv 给出分块读数、平方和与秩扫描。contrasts.csv 固定参照基，仅重采样目标。subsets.csv 记录条件子集。transfer.csv 的 mean_inner_product 是逐行平均梯度与留出关系梯度的内积，正号指小步 SGD 的一阶帮助。mean_projection、pair_sd 和 pair_variance 是把每对文档先平均再投影到留出梯度单位方向的结果。两种平均的权重不同。它们不能代表自然批次的均值或方差。audit 下的 refit.csv 对两端文档重采样，matched.csv 匹配提示位置或行为，composition.csv 核算分母贡献、逐条平均、去掉一簇及跨集合首词元不重复的结果。文档对重采样分位数描述样本构成敏感性，平方均值的有限样本偏差可能使点估计落在分位带外。

## 重现顺序

下面记录本次顺序。完整重放需要一张可容纳检查点与梯度工作区的 GPU 和新的空输出目录。读取已有结果只需上一节。第一次测量的环境错误与后续运行分开保留。

```bash
source "$code/env.sh"
export EVIDENCE_OUT=/data/250010109/MoE_Router/experiments/1214_evidence_gradient_replay
for m in qwen06 qwen8
do
  python "$code/collect.py" "$m" --subdir run1
  python "$code/analyze.py" "$m"
  OPENBLAS_NUM_THREADS=1 python "$code/robust.py" "$m"
done
python "$code/composition.py"
python "$code/figure.py" "$EVIDENCE_OUT/view"
node "$code/check_view.cjs" "$EVIDENCE_OUT/view"
python "$code/verify.py" "$EVIDENCE_OUT/view"
```
