# 12 月 23 日　阶段内写入机制

[H19](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [测前预测、方法与边界](protocol.md) · [实现](../../../../../Projects/small-model-moe/code/1223_write_mechanism/) · [执行盘](/data/250010109/MoE_Router/experiments/1223_write_mechanism/) · [访问](access.log)

星宇授权执行上轮两项分析。只读本地保存权重，原任务和侧线交付不变。训练时间按现有记录用 UTC+8。


[侧线低频效应复核测前登记](spectrum.md) · [补充输入](spec_assets.json) · [核验](spec_access.log)。独立新样本，额外验证预测难度和八维内其他分组。

[写回等长与方向交换](cross.md)　基于已查看的 D 第 1000 步两批结果，另保留预先指定的 512 篇。

## 技术核验与恢复

Full 两步均通过。Base 61036 的 8 篇 pilot 中，将末 8 个输入改成同一词后，前缀状态最大差超 0.0001，未进入 Base 评分。保留 [d1.log](/data/250010109/MoE_Router/experiments/1223_write_mechanism/d1.log)。准备分层比较原生前向、常规专家分组与固定行数的专家计算。原始前向阈值不变。Full 的 512 篇等长诊断独立执行。

[分组误差检查](/data/250010109/MoE_Router/experiments/1223_write_mechanism/numeric.log)。两次前向分开时原生与回放均为最大差 0.00011444，均差 5.08e−6，有 3 个前缀位置越线。只固定每个专家的矩阵行数、稳定分组，差为 0。两组放同批前向，原生和回放差也都为 0。支持浮点矩阵形状差异的解释。改为同批前缀核验，仍要求 <0.0001，实际评分方法与所有样本不变。批次 Full 与 Base 61036 为 32，其余 A/B/C 为 96，全部 FP32。阶段内条件只改读者，未重跑 Full 评分。脚本版本已存档。

[35 个划分全局等 TV 复核](global_tv.md)　原独立检验已完成。分组间扰动幅度不等，另加事后分析。

## 02:00–02:03 复核与判断（北京时间，AI 分析）

[一分钟组会稿](../../../../../daily_research_reports/1223/write_mechanism/组会简稿.md) · [八图与解释](../../../../../daily_research_reports/1223/write_mechanism/index.html) · [会前原意](../../../../../daily_research_reports/1223/kv_overlap/会前对接逐段解读.md) · [旧 d160](../1219_loop/write.md#L101)

**决定。** 跨阶段先保留新投影。同一阶段的写入不能只凭相似度、读出变化量或离上一轮的距离来删。优先区分当前读取的贡献和未来作为融合来源的贡献。本轮未改训练，也未设计新的写入间隔。结果来自短窗的冻结模型。

1. [单读者及分解](paired.csv) · [样本](index.csv) · [真实例子](example.csv)。Full 第 1,000 步，换上轮 K、F 后，A、B、C 各段中间轮与末轮的增损差，在新 256 篇分别为 0.00273、0.08046 和 0.00492 nat／目标。只有 B 在 384 篇和新 256 篇的逐项 95% 区间均为正。B 在新样本单换 K 差 0.00285，单换 F 差 0.08315。固定 L6，读 L4 比读 L5 多伤 0.03932 [0.03310, 0.04570]。没有通过 0.001 容忍线的相邻整份 KV 替换。L9 仅重配历史值损伤小，但保留了 K9，新增 V9 原权重也仅 2.48%。
2. L7 输入、投影交叉互换。Full 的旧输入配当前投影为 0.00450，新输入配旧投影为 0.07017。差为 0.06567 [0.05758, 0.07429]。Base 第 61,036 步的两项分别为 0.04902、0.71213。此处只借 L6 输入及 Stage B 的写入器参数，Base 的 L6 没有原生写入。不能由跨阶段错配推断投影谱导致同阶段 K 重合。
3. [等长写回](cross.csv) · [另取的 512 篇](spectrum_index.csv)。Full 第 1,000 步，16,384 个目标。只换旧 F，L5、L6 的读出差绝对 RMS 为 0.30471、0.31811，写回差为 0.70704、0.49251，增损为 0.08891、0.01035。幅度匹配后原方向的增损差仍有 0.02801 [0.02279, 0.03323]。固定 L5 或 L6 误差时，放进 L5 比 L6 多损失 0.02490 或 0.01396，支持接收位置与剩余计算有影响。不能单独归因于专家。按预期控制幅度，原方向差仍保留。方向差在 L6 区间跨零，不能声称一致的方向排序。行名 loss_56 表示在 L5 放入来自 L6 的误差。
4. [按层相关](association.csv) · [方向干预](spec_estimates.csv) · [原生难度箱](spec_bins.csv) · [事后跨分法等 TV](common_estimates.csv)。Full 两批各九个层内，重合对单换 K 损伤的 Spearman 绝对值均小于 0.10。Base 成熟权重在同一批 512 篇上独立检查侧线的低频发现。固定 L9，按原生 NLL 分箱匹配后，低频 682、高频 7,939。较齐减较不齐对两者的差为 −0.05775 [−0.07600, −0.03955]，通过方向预测。按绝对值排第 6/35，未通过前二判据。把 35 种分法的注意力总变差也配平，差 −0.02796 [−0.03775, −0.01832]，排第 7/35。同一批数据两种算法，不能算两次确认。尚未区分词面、句法、语义和投影谱造成的重合，没有直接检验长尾学习。
5. [训练验证损失快照](train.csv)。换写依赖的检查点对齐至 A/B/C 第 6,000 步，Full 500、1,000 步。新样本第 1,000 步稀疏减 Full 在 L2、5、8 为 +0.00381、−0.06091、+0.02107。两步差值的变化在 L5 为 −0.04216，L8 为 +0.00982。否定统一的训练适应方向。训练日志四组共同至第 1,500 步，三组至 7,500 步。A、B、C 在 7,500 步原生 NLL 为 3.45646、3.45529、3.46855。单种子，早期差值，不作胜负裁定。共同归档中未见[每段首写](../1223_v7stage/protocol.md)与[限制历史来源](../1223_v7aligned/protocol.md)的评分文件。下一步查看这两项同进度的净收益，原测前终点不变。

**核验。** 所有区间均按篇 5,000 次配对重采样，未做多重比较校正。输入 128 个词元，末 32 目标，全因果可见窗一致。[核验输出](/data/250010109/MoE_Router/experiments/1223_write_mechanism/verify.log) 已检查 35 份数组档案全部有限，1,160 个前缀互异，含 8 篇技术检查。Base 在 H19 主样本参考值与九种单点替换按篇复算误差小于 0.0001。重新注入写回差与实际换 F 的平均绝对偏差小于 0.000002，等长误差上限 0.00000191，TV 控制误差低于 0.000002。主实验与追加实验在共同 40 分钟预算内完成，单进程，不启动新训练。原始失败留存。输入摘要见 [预登记校验和](/data/250010109/MoE_Router/experiments/1223_write_mechanism/pre.sha256)。[代码与数据清单](/data/250010109/MoE_Router/experiments/1223_write_mechanism/verified.sha256)。

### 从已完成的数组复算

在项目根目录加载环境。以下只在临时目录复算，避免覆盖项目中已登记的结果。train.csv 为从训练日志读取的动态窗口，独立复算时只比较上述共同步数。各项完成后停止，不自动重提任何工作。

```bash
source Projects/small-model-moe/code/1223_write_mechanism/env.sh
export PYTHONPATH="$WM:$C/1223_k_overlap:$PYTHONPATH" KOUT="$WO/../1223_k_overlap"
saved_records="$WL"
export WL="$(mktemp -d)"
cp "$saved_records"/{index.csv,spectrum_index.csv,assets.json} "$WL/"
python "$WM/stats.py"
COMPLETE=1 python "$WM/verify.py"
python "$WM/cross.py" stats
python "$WM/spec_stats.py"
python -c 'import global_tv; global_tv.stats()'
for f in paired association example cross spec_estimates common_estimates spec_bins
do
    cmp "$WL/$f.csv" "$saved_records/$f.csv" || exit 1
done
```

原始生成顺序为 data.py、spec_data.py、probe.py full-1000 full-500、cross.py、remaining.sh、spec_stats.py、global_tv.py。只在新执行目录中重新生成。remaining.sh、tv.sh 会加载原环境，另起运行需显式改写目标路径。图由 draw.py、follow_fig.py、follow_fig.tracks()、render.sh 和 page.py 构建。已完成后从统计表继续即可。

**收尾核实。** 02:04 由冻结原数组分开复算七张统计表，逐字节一致。[复算输出](/data/250010109/MoE_Router/experiments/1223_write_mechanism/redo.log) · [页面检查](/data/250010109/MoE_Router/experiments/1223_write_mechanism/view.log) · [导航](/data/250010109/MoE_Router/experiments/1223_write_mechanism/entry.log)。本轮停止，未启动后续训练。
