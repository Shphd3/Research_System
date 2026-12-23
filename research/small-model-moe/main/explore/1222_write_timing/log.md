# 12 月 22 日　H18　末次 KV 写入时机

[H18 的问题、测前预测和三组对照](../../problem_anchors/10_loop_mechanisms/H18_write_timing/anchor_cn.md) · [H16 的旧记忆对照](../1222_loop_evidence/log.md#L92)

## 方案固定，尚未运行

星宇确认先把 A、B、C 的作用写清楚，要求每个比较都对应一项认识更新和写入决策。当前请求仅固定研究问题与干预设计。没有启动模型、训练或申请资源。

核对了[训练时的 V7 实现](/data/250010109/MoE_Router/experiments/1220_pair/d384/src/v7_arch.py#L120)与[恒杰协作源码](../../../../../Projects/small_model/users/HengjieCao/code/loop/v7_arch.py#L120)，文件摘要一致。独立预审指出 L6、L7 的历史混合和归一化不同，直接前移也改变 L6 查询与记忆的配合。因此保留 B 作中间对照，净效果直接比较 C 和 A。原写入安排是否塑造了层间分工仍待检验。

恢复入口为 [H18 第 6 节的核验条件](../../problem_anchors/10_loop_mechanisms/H18_write_timing/anchor_cn.md#6-minimal-falsification-tests)。独立评估材料、运行预算和数值复现界尚未锁定。后续方案仅为候选。

每项比较完成后，先对照测前预测给出实测差值、分母和区间。接着说清哪一种解释得到支持、哪一种依然可能。最后说明写入策略的哪个选择因此改变，下一项对照为何能区分剩下的解释。若决策没有改变，明确写出原因。

## 12 月 22 日　执行前

星宇授权执行两部分，对应三组时机诊断和 D 的输入处理检验。原预测保留。先锁定[测前方案和判断界限](protocol.md)，再取样、核验、实测。诊断组随同一批材料计算，单独解释。

### 实现核验 01

[第 1 次技术核验](/data/250010109/MoE_Router/experiments/1222_write_timing/run01.log)在 8 篇试样的原版 A 即失败。全序列参照返回元组的第 6 号下标是 L8 末态，误用作 L9。改读第 7 号下标，与原重放器解包一致。[旧脚本](/data/250010109/MoE_Router/experiments/1222_write_timing/test18_01.py)已保留。没有计算正式指标，全部材料和判据不变。

## 两部分结果与认识更新

[离线图解](../../../../../daily_research_reports/1222/write_timing/index.html) · [各项差值和区间](effects.csv) · [各组绝对值](arms.csv) · [逐文章损失](articles.csv) · [真实词例](examples.json)

第 15,259 步，1,024 篇 × 32 个目标。按篇成对重抽 10,000 次。下表单位为 nat/目标词元。正数代表左边一组损失更高。表中 C−B 将数据表的 B−C 反号并交换区间端点。

|比较|均值与 95% 区间|改变的判断|
|---|---|---|
|B−A|+0.07061 [0.06559, 0.07576]|同到 L7 启用，早生成有代价。层间输入处理仍混在其中。|
|C−B|+0.02390 [0.02132, 0.02652]|同一份候选给 L6 提前用也受损。多用一层不能预设为收益。|
|C−A|+0.09450 [0.08857, 0.10042]|与原预测一致。872/1,024 篇损失上升，冻结模型保留 L7。|
|B−D|+0.01925 [0.01500, 0.02345]|L7 的输入处理能挽回一部分。|
|D−A|+0.05136 [0.04707, 0.05560]|恢复率 27.26% [22.04%, 32.09%]，未满足接近标准。D 使 724 个首选变错、504 个变对，分母 32,768。|
|D6−D|+0.01980 [0.01729, 0.02237]|适配后提前使用仍受损。|
|Drop−D|+0.00185 [0.00154, 0.00215]|去掉重复的历史末槽未能救回预测。该操作还改变来源数与缩放。|
|Past−Self|+0.04330 [0.03938, 0.04721]|只换历史词增损 0.04625，只换当前词 0.00296。优先追问跨词位读取。|

[另一批文章和后期权重](effects.csv#L18)的 C−A 均为正。第 15,259 步复核组的恢复率为 37.99%，第 30,518 步主测和复核分别为 22.97%、28.99%。两个检查点来自同一次训练，同一套目标重复评估。分母合计 1,536 篇、49,152 个不同预测位置。两批数据长度与文章一起变化。

**仍成立的反例。** L6 可能只把已有线索转成后来查询熟悉的键。即使语义没有增加，替换键也会改变两条通路的权重。历史位置和自位置数量不等，两者也不满足损失可加。问题因此从“是否前移”收窄到“原本每个词已有的局部状态能不能低成本地恢复历史记忆”。具体候选见 [Anchor 第 8 节](../../problem_anchors/10_loop_mechanisms/H18_write_timing/anchor_cn.md#8-claim-boundary-and-next-decision)。没有启动新训练。

### 证据与复算

- [资产核验](input_access.txt)、[样本口径和指纹](panels.csv)、[原文行号与前缀摘要](index.csv)、[权重摘要复核](/data/250010109/MoE_Router/experiments/1222_write_timing/panels.log)。与 H16 的已用材料及本轮互相按前 128 词去重。不是训练集全量去重保证。
- [测前摘要](before.sha256)、[正式脚本摘要](code02.sha256)、[干预程序](../../../../../Projects/small-model-moe/code/1222_write_timing/test18.py)、[完整运行记录](/data/250010109/MoE_Router/experiments/1222_write_timing/run02.log)、[逐目标原件](/data/250010109/MoE_Router/experiments/1222_write_timing/)。只使用本地空闲 MIG，未改作业。原始文件按步骤和样本标识命名，pilot 仅用于校验。
- [第一次失败](code01.sha256)的原脚本保留在执行盘。修复后，每组首批用同一候选走全长前向，核对后缀重算。又在独立的 8 篇技术试样上从原权重分别构造 A/B/C/D/D6/Drop，避免共用写入实现掩盖错误。[复建程序](../../../../../Projects/small-model-moe/code/1222_write_timing/check18.py)与[原始核验](/data/250010109/MoE_Router/experiments/1222_write_timing/verify01.log)可查。两类检查平均绝对误差最大均低于 0.000002。另有只读独立复核，主组净差和恢复率与记录一致。
- [核验结果](audit.txt)、[统计程序](../../../../../Projects/small-model-moe/code/1222_write_timing/evaluate.py)、[交付清单](artifacts.sha256)。原始指标用下列命令从本地数据复算，写出副本时不要覆盖冻结文件。

~~~bash
source Projects/small-model-moe/code/1222_write_timing/env.sh
python "$TW_CODE/evaluate.py" 15259 main
python "$TW_CODE/audit18.py"
~~~
