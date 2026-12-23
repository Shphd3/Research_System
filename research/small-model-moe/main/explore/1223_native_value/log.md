# 1223　原生读取与换读的 Value 作用

[H22 补充问题](../../problem_anchors/10_loop_mechanisms/H22_common_update/native.md) · [旧对照](../../experiments/10_loop_mechanisms/E22_common_update/depth.md) · [代码](../../../../../Projects/small-model-moe/code/1223_native_value/) · [输入](assets.json)

## 测前记录

用户授权在原生读取层补测，以下为 AI 测前判断。旧实验固定末轮的 Q、K，换读上一轮融合值后，前段替换新值更伤，中段恢复历史比例更伤，末段幅度配平后不明确。若分工属于本轮更新本身，原生 L2 仍应更依赖新 V，L5 仍应更依赖历史配比。如原生次序反转或仅换读成立，限定旧结论。L8 探索，不设方向。

同一 V7-Full d384，第 6000 步主结果，第 3000 步同轨核对。每次只改一个读者的融合输入。设 b=2,5,8，固定自身 Q 和 K、注意力掩码、V0 直读、历史槽及当前份额 g。基准是 Fb。只换新值用 Fb+g(V前−Vb)。只恢复旧比例用 (1−g)F前+gVb。后缀重算。另按每头每位置将两个改动缩至各自原始向量长度的较小值，判断是否受改动大小影响。与原 E22 的 L3/L6/L9 在同样 Fb 起点下按篇配对，读者特异的损失变化不等于纯 Q 作用。

每篇 128 输入，末 32 个目标，512 篇。整篇配对自举 5000 次，种子 122322。D=恢复旧比例增损−换新值增损，正值表示恢复旧比例增损更大。列 95% 区间，三段主比较另看 98.33% 区间。若区间跨零不定方向。原生、等幅均支持才说稳健。恢复项可为负，不能把两项相加。先查 32 篇重放与空操作、历史配比代数重建、旧对照复算和未来位置检查，误差不得超过 1e−4。失败保留记录并修复。仅本机空闲 MIG 单进程，预算 12 GPU 分钟，两个检查点后停止。
测前 2026-12-23T04:14:15Z · HEAD 3755fb33e3f7257e75ebf0a20ec0dc9c17ece9c1 · 原始目录 /data/250010109/MoE_Router/experiments/1223_native_value 。
执行 2026-12-23T04:15:03Z · 根目录 source Projects/small-model-moe/code/1223_native_value/env.sh，然后 python -B -u $NV_CODE/native.py 。测前哈希见 [freeze.sha256](freeze.sha256)，原记录另存 pre.md。输入严格检查和哈希见 [access.txt](access.txt)。

## 完成记录

[汇报与图](../../../../../daily_research_reports/1223/meeting_report/native_value/index.html) · [主表](overview.csv) · [配对区间](effects.csv) · [核验](audit.txt) · [输入](access.txt) · [运行记录](/data/250010109/MoE_Router/experiments/1223_native_value/run1.log)

两份权重在空闲 MIG 3g.40gb 上顺序执行。峰值分配 3.10 GB，模型载入与推理每份约 24 秒。32 篇先核验，两个检查点下的空操作、未来信息、原结果复放误差均为零，历史比例与新值重构和向量等幅误差均小于 0.000002。全量 2 × 512 × 32 个原模型目标损失与 E22 逐个一致。新实验分别保存未改与 12 项干预。原始输出与哈希见 [清单](manifest.sha256)。自查无模型重训，无新数据或独立种子。

根目录 source Projects/small-model-moe/code/1223_native_value/env.sh 后，依次运行 NV_CODE 下的 input.py、native.py、stats.py、audit.py 和 draw.py。已存在的逐词输出不重复写。使用仓库的 paperdraw.py screen 核验交付图。初版绘图脚本取仓库根目录时少上一级，修正定位后绘图。推理输出未变化。

**AI 解释。** 在两份权重上，原生 L5 完整替换新 V5 比恢复历史比例损伤更大。对应 L6 换读的排序相反。第 6000 步 L5 两种改动配平幅度后差值不明确，换读 L6 恢复旧比例仍更伤。第 3000 步 L5 等幅后换新值的损伤更大。原生中段也更依赖旧配比的预测未获支持。前段完整干预的次序保留，原生配平后未通过三段校正。末段不做稳定分工推断。接收层、替换情形与下游路径不能进一步分离。仅限 V7-Full 这组网页，不能断定 Base 应何时刷新。研究者裁定待定。
