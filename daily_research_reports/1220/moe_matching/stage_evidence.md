# 从共享预测到更新保护的实验索引

2026 年 12 月 20 日 · 北京时间。本文只汇总暂停前的已有结果。研究解释和重启建议为 AI 阶段判断。

[一页结论](stage_summary.md) · [主问题与原假设](../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md) · [实验记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md) · [执行状态](#pause) · [恢复入口](#resume)

<a id="premise"></a>
## 1　导师的提问与 V5 的判据

[1214 主讨论 18:23、19:11](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1214-小模型训练10-主讨论-勘误转写稿.md) 提到基础知识和后续学习的依赖。[1216 主讨论 06:51–07:17、09:44–10:09](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-主要讨论-勘误转写稿.md) 把 Cluster、Nested 和专家拆分、Gating 连在一起。[1218 主讨论 26:31](/root/.codex/attachments/a998243d-ab22-43bf-a75f-08e9445b59b1/1218-小模型讨论12-主要讨论-勘误转写稿.md) 给了更细的判断依据。同一公共专家可以输出物理或数学相关的信息。后续分发可以问这一次它算出了什么。这里沿 MoE 拆分分工总结。

**H1　Nested。** 对同一例外，学过相关公共关系应比学过等量无关关系更快。打乱对应关系后若收益不减，就不能归因于复用该关系。

**H2　Cluster。** 若两篇文章确实需要同一种修正，按相同功能写入应提高另一篇的完整预测，并经得起后续训练。打乱分派仍同样好，或者仅有专家偏好相似，就没有证明共同更新有益。

**H3　V5。** 有害覆盖或波动超过正迁移时，分开更新可能使可用步长变大。若同一前向配上分组优化器或分别调好的 QK、V 步长就能追平，架构收益须撤回。[V5 §4–10](/root/.codex/attachments/8248bb7c-211d-47b7-bb14-43d47df97bdf/共享与分离注意力的长尾学习效率_V5.md) 的保留推导从局部 Value 恢复出发。理想分组算例的 30.10 倍含预设步长，不能套给可学习 K 专家。

**三项决策。** 读什么取决于 QK 把注意力给了哪个来源、VO 传了哪些内容。调用谁取决于部署时可见的前缀和公共计算输出。让谁写入取决于训练后已知的预测误差与更新规则。给正确词的答案只能用于训练反馈或事后上界。三个决策要分别与同起点的简单替代比较。

## 2　合成任务用来拆清因果

给模型一张新表。Birch 的钢笔是银色，Elm 的钢笔是红色，另有两只钟。Field 是 Elm 的别名。常规题要读红色，换地点的提示要读银色。每次都重抽颜色，模型必须找行。人指定表格、提示入口和四种操作。模型学别名、操作组合、应走哪一路及如何改变匹配。

|记录|决定性对照|认识更新|
|---|---|---|
|[S30、S59–61](../../../research/small-model-moe/main/explore/1217_unet_moe/../1216_causal_experts/log.md) 与 [U35n、U43b、U53](../../../research/small-model-moe/main/explore/1217_unet_moe/log.md)|S61 八个世界，每世界 65,536 段里只有 1,024 段例外。多种变换对单非线性变换，512 步成对答对率 59.69% 对 24.47%，末点 97.29% 对 89.55%|按需求选择变换有用。S60 例外翻倍后双方末点均 100%。U53 结合细、粗来源后，复习仍丢掉约四分之一原答对的旧题|
|[Cluster × Nested](../../../research/small-model-moe/main/explore/1217_unet_moe/synthetic_structure.md) 与 [Q3x、Q4a、Q21](../../../research/small-model-moe/main/explore/1217_unet_moe/qk_interference.md)|四格试验 24 个独立家庭、96 世界，保留预热失败和可辨识性问题。Q3x 约等参数与训练矩阵乘下，学门 5/96、共享 0/96、理想 14/15，分母为不同配置与世界的组合。Q4ar 原始前缀 27 条均未过预热|不能把不会读表的初始模型当作路由弱基线。Q21 同初始能力下，共享和理想路由平均确认 346.8、260.1 步。近零起点的理想路由仅 94.2 步，同时降低了初始风险|
|[Q12c 协议](../../../research/small-model-moe/main/explore/1217_unet_moe/v5_second_confirmation.md) · [40 世界复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/c2fresh/world.csv)|共享、同率独立 Adam 共享、可学习分离、理想分离的确认步均值依次为 349.8、322.5、166.5、91.8。严格通过 16、23、35、40 个，未达按 384 计|功能分配有效，发现正确分工仍耗时。打乱对应多用 75.6 步。可学分离混训末风险高于共享 0.02790，复习增损却较小，0.00259 对 0.02008|
|[Q72 逐世界](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/q72cert/world.csv) · [配对区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/q72cert/pairs.csv)|新世界 174801–174960。调优单读、连续 K、独立四答的持续确认分别为 165.83、200.93、138.68 批。四答相对单读早 27.15 批，校正区间 [5.10,48.48]。首次过线后不掉且严格通过为 132/160，单读 140/160|回看至复习末的持续确认更早，首次后稳定性没有同步占优。近期反馈单读 149.25 批，与主项差的区间跨零|
|[Q74、Q75、Q76](../../../research/small-model-moe/main/explore/1217_unet_moe/qk_interference.md) · [分责复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/q76cert/arms.csv)|把正确答案纳入训练责任，24 批正确率从 41.19% 提至 58.63%，到 72 批已反转。旧题复习转错，不保护 474/184155，只护门 440/183755，只护 K 51/184172，两者都护 2/184136|保护私有 K 有具体价值。分支在混训中已分开，不能判定阈值优于同点固定冻结。Q77a 首世界字段重名，0 世界验收，Q74c 仅有配置|

**Q72 方法与成本。** 共享 QK 上叠加三组可学习的有符号 K 缩放，V 共用。每路独立归一化与预测。训练责任与门的事前概率和该路给正确颜色的概率之积成正比。公共概率至少 0.95 时保护门和私有 K，V 仍更新。部署只凭前缀选一路。每批 64 题，普通与三类稀有各 52、6、4、2。公共预热 384 批，再混训 384 批和普通复习 128 批。普通准确率至少 98%，相对预热的超额风险增加至多 0.02。三类各至少 95%，超额风险至多 0.10。每 12 批测一次，持续步取保持到复习末的合格段第三点，失败按 384 计。

相对调优单读，四答的混训样本少 16.37%，计入公共预热少 4.94%，再计提示监督少 2.91%。到该点训练矩阵乘加 388.76 对 375.70 百万，实测 CPU 约 1.030 对 1.040 秒。Q74 三个开发世界接到逐层 MoE 也更早达标，但四路每题约四倍计算。真实预训练不能靠枚举各层组合解决分发。

## 3　真实语言究竟改善了哪一步

同表只比较本行相同数据与起点。损失为每个目标的负对数似然，越低越好。首见按当前窗口是否已经出现目标词计算。低频词按语料统计，低频 SAE 特征按字典激活计，低频预测功能要以关系或干预另外定义。三种频率没有一一对应关系。

|证据|只改变什么|观察与限制|
|---|---|---|
|[v06 固定基座 U2](../../../research/small-model-moe/main/explore/1217_unet_moe/v06_transfer.md) · [E1v 全网](../../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md)|独立试答与 Top-1、连续调制、标准逐层 MoE|固定基座上按概率混合比均匀混合整体低 0.003325。全网四个新起点首见相对标准末三个测点均值高 0.000352。平均曲线首见降 0.01 并连续确认，标准、连续、四答分别用 131、157、157 万标签和 10.12、13.16、21.51 秒。逐起点诊断不能推出固定减速比例|
|[E28s、E32](../../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md)|输入实际位移、首见额外目标、门分别打开|各自改变首见 −0.006717、−0.009332、+0.000590。三项同时开启仍为 0/12 联合质量提前。E32 真实稀疏路径换人 7.68%，未省数据|
|[E48 配对表](../../1219/moe_router/e48_paired.csv) · [同质量比较](../../1219/moe_router/e48_match.csv)|原生与逐头后继读取都加相同输入步长和首见监督。历史候选由词元精确匹配提供，采纳量由前缀学习|四起点，混训 4,194,304 目标。每次评估 262,144 位置，其中首见 42,665。整体、Common、首见、重复分别 −0.042794、−0.042810、−0.010058、−0.160906。旧搭配 −0.312159，变化搭配 +0.000224。三起点在 640 步确认原生 768 步质量，全部 12 格只有一格兼省更新时间|
|[E59v](../../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md#e59-out) · [关门干预](../../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md#e59x) · [曲线](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e59vpanel/learning.csv)|普通监督下连续表征匹配，分别与原生、精确匹配比。再固定训练结果关闭读取|四起点，混训 4,194,304 目标，评估 524,288 位置。末三点平均首见比原生低 0.012025，比 E48 低 0.001641，未达预设 0.002。关闭额外读取后，末点首见只回升 0.00029，重复回升 0.23673。与原生比复习多退 0.005667。训练可能改变主干，尚不知由哪处写入造成|
|[E62、E65–67](../../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md) · [E86](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e86-out) · [E97](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e97-out)|从较大模型到按读出换第二专家，再到用上批 W₂ 位移教门，最后给两边相同的更新加速|较大模型的首见与重复没有同时过线。E66 改了 1.13% 的专家组合，被替换权重只占 0.0948%。E97 补齐步长后，相对 E59 的首见从低 0.001998 变为高 0.000077，旧搭配仍有改善|

**过程与效率。** E48 的 12 个比较来自四起点乘三个实际质量门槛，4 个提早连续确认。E59 与 E48 的联合优势不稳定。[E72 成本](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e72-out) 的六层条件下，原生、E48、E59 的训练估算为 36.999、37.024、38.728 MFLOP/输入。不同模型、设备与复习长度的时间不拼接。后面的 E133 每个学习率的三种方案在同一卡执行，未与 E48、E59 同表重跑。

**附带结果。** [A13p 与历史 A0](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_hist/paired.csv) 在 5 亿、10 亿有效目标上，首见为 8.27104 对 8.38803、7.66076 对 7.75991。10 亿时整体和重复分别低 0.07369、0.59664。它同时改了上下文范围、Q 来源、位置和 V，不能归因于新 Router。两点差距缩小，无法推出标度律。A13b 不再续训。

## 4　训练动力学证据能把拆分位置定下来吗

先取一个真实例子。在两篇文章里，当前词都是 New，答案都是 Jersey。一篇前面还没见过 Jersey，另一篇已经见过。这样的配对把词的身份固定。另设中间组，答案见过但搭配是新的。比较同一参数起点，从一组学习后，另一组的正确词损失降了多少。AdamW 本身的惯性也会改变预测，所以只在相应实验中，使用没有新梯度的同一步作参照。

|记录|决定性观察|哪一步推论应停下|
|---|---|---|
|[T1–T3、T7](../../../research/small-model-moe/main/explore/1217_unet_moe/representation_transfer.md) · [重叠勘误](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#overlap)|T2 首见与重复的跨组 QK 净降损为 −2.147、−1.409 毫 nat，V 为 +3.488、+6.609，FFN 为 +7.024、+11.842。T3 新搭配能帮助两个端点。T7 换文档与目标词后 SAE 无稳定增量|旧语料抽样先打乱再截取，原先按行号排除不严。保留原方向，依靠新六层轨迹复核。不能把三类词当作互斥专家标签|
|[E71](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e71-out) · [E88](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e88-out) · [E100m](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e100m-out)|2841 的第五层 QK，首见与已见旧搭配的双向净降损从第 128 步 +5.132、+6.596 到第 2048 步 −1.370、−3.373 毫 nat。2842 也翻转。后期 V、FFN 和整网平均仍互助。换供体后的两模型 QK 更新偏好残差相关中期 −0.039、后期 0.604|层和阶段确实重要。后期分化集中在部分样本，相关系数不能给出每次应否写入。来源划分也不是十次独立训练|
|[E90](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e90-out) · [E99](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e99-out) · [E99c](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e99c-out) · [E101](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e101full) · [E104](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e104-out)|第五层晚拆比从头拆少伤首见，但相对始终共享仍增损 0.08831，重复降低 1.61673。换第三层的首见增损 0.08629。原生加三项类别常数就能降低整体 0.05631，超过后拆的 0.04794|候选出现状态提供很强的校准捷径。由冲突直接推出应拆该层，未通过。不同头、动态触发与渐变也没有建立全面优势|
|[E96](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e96-out) · [E102](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e102-out) · [E108–111](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e111layers) · [E112](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e112-out)|128 对可控事实，曝光八次后，原句与改写的相对答案优势为 0.09467、0.01063。E112 在同点保护 VO 与 FFN，后期绑定指标回收 72.2%。二选一损失低 0.009811，但找到这两个候选的损失高 0.013980，完整 NLL 高 0.004169，区间跨零|“保住关系”不保证“更容易说出答案”。只保护 QK 时原句 NLL 降 0.003305，改写反增 0.003645。不能拿单一指标验收|
|[E113](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e113-out) · [E114](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e114-out) · [E115](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e115-out) · [E120](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e120-out) · [E126](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e126-out)|另一篇文章里，学过 equal status 对 equal ___ 的帮助超过学过 final status。晚期模型的匹配优势从 32 步的 0.29566 降到 2048 步的 0.11356。固定末词再改倒二词，32 步线索效应 0.11671，前向只传 V 的变化仍有 0.09814，只传 QK 为 0.01086|线索确实能改变回答。去掉新增输出头或 FFN 权重差比去掉 QK 更损害这组关联，说明信息经过哪里和学到哪里需要分测。远处线索的迁移证据较弱|

### SAE 和训练反馈能否跨文档选出共同学习者

|证据层次|实测|可支持的结论|
|---|---|---|
|激活相似|[Q14、T7](../../../research/small-model-moe/main/explore/1217_unet_moe/representation_transfer.md) 与 [E121](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e121-out) 比较原始状态、主成分、词条件残差、随机稀疏和 SAE。E70a2 第 2048 步、第五层 norm1，65,536 个训练位置，宽 1024，Top-16，两本字典校准解释方差均约 74%|共同激活可描述结构。给定早期真实收益时，远处线索的后期预测 R² 增量 +0.0424 和 +0.0350，第二本区间跨零，相邻搭配均未增益。尚不值得给每个训练位置增加 SAE|
|预测偏好|[N11a](../../../research/small-model-moe/main/explore/1217_unet_moe/log.md) 先依开发集上六对专家的预测效用给特征分组。四个 LM、24 个 SAE，未训练 LM。ph_heads 在 262,144 个位置上同组借用比同频错配损失低 0.003301，却比原生高 0.010939|同组确有部分偏好可借。六组由专家效用定义，不能说激活自然分成六类|
|真实更新|[E117b–d](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e117-out) 控制原生门分布，受体与供体换文档、换主特征。模型 2841、2842 分别有 59,628、64,765 个受体位置。32 步同组相对其余组的优势为 +42.60 [−5.56,88.94] 与 −21.22 [−65.27,23.59] 微 nat|两组区间都跨零。合适的预测搭档不能直接作为更新标签。共激活仍可能有重叠|
|同位置持续性|[E128](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e128summary.csv) 让受体用自己的真实答案从六个已发生的末层 FFN 写入中挑即时最有利者。随后训练 32 步，相对六臂均值仍有 +247.22、+265.65 微 nat。两个模型各自 16/16 窗为正。借用原专家偏好为 +24.47、+10.62，错配偏好 +31.17、+56.08|同一位置上的事后选择有价值，实际预测时看不到真词。另一个目标词如果也能选出持久扰动，就不宜解释为真实功能簇|
|反例与部署|[E139](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e139compare.csv) 在匹配频率、出现状态和先验概率的 12,737、14,139 个位置上，真词自己挑比替代词自己挑低 15.6、44.9 微 nat。两区间跨零。若都对真词计分，真词挑仍高 203.1、238.4 微 nat|答案确实提供信息。任意候选概率的持久移动也能产生很高的自选分数。严格匹配只覆盖约四成位置|
|跨文档分发|[E141](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e141report.csv) 前半批拟合、后半批只看前缀，分别 29,650 和 32,265 个受体。加专家响应差得 +21.2、−27.3 微 nat，加条件 SAE 得 +40.9、−16.2，随机稀疏得 +39.0、−15.2|未复现 SAE 增量价值。两半批仍使用同一组六个供体分叉，尚未证明把新受体写进去会帮助第三篇|

E128、E139、E141 使用每模型 16 个窗口等权。微 nat 是百万分之一 nat。受体相对于六个分支均值的改善，不保证相对于不做此次更新也有改善。[E122](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e122-out) 与 [E123](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e123-out) 还表明，给定同一正确答案时，末层几何就能解释大部分早期预测能力。移除输出头差异后，原生 32 步的预测协方差降低 73.6%。该比率不等于输出头贡献了 73.6% 的训练收益。

## 5　近期训练结果和强基线

**基准条件。** E129、E131、E133、E145、E146 的标准模型为六层，宽 256，四头，全局因果注意力，逐层 FFN 四选二，均衡损失系数 0.01。总参 8,922,368，按选中两位并含嵌入表计 7,349,504，实际训练矩阵仍算四位。续训均从第 2048 步开始，每步 8192 个有效目标，再训 2048 步，共 16,777,216 个新目标。开发集 512 段、131,072 个位置，Common 104,687、低频首见 21,190、低频重复 5,195。以下两段训练语料互不相交，但使用同一开发评估集。不可将 A、B 的绝对差归给方法。未启用独立终验。

**门槛。** 相对同率同优化器对照，追加第 1792 和 2048 步都需首见至少降低 0.002，组内同向，整体不增，Common、重复各最多增 0.001。另看四项同时达到的实测点和下一次确认，不插值。每个指标都是损失，越低越好。

### 5.1　E131–133 已完成，定位为优化器强基线

- [E129](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e129-out) 与 [E131](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e131-out) 分离步幅、方向和二阶矩。E131 新增 8/8 条完成。输出头 β₂ 延长至 0.999，在 0.0002 上首见低 0.07152。让专家借其他专家同通道的尺度，未胜错位。
- [E130](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e130-dev) 提醒，旧搭配总分变好可以同时伴随新搭配起步慢。[E132](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e132results.csv) 沿用 64 组自然搭配，新增四组各两种曝光与跳过，共 12 条完成。延长记忆相对原生，2048 步正确 NLL 从 6.5624 降至 6.4810，语境效应从 0.04063 增至 0.07437。但相对自身第 32 步，NLL 反弹 0.3891，高于原生 0.1751。绝对成绩好不能证明遗忘慢。
- [E133 配方与判定](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e133-out) · [全量曲线](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e133finalqa.csv) · [选率日志](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e133choice.log) · [联合门槛与计时](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e133quality.csv)。E70b 种子 2842，训练 B，行号 [495536,561072)。每组独立比较 0.0002、0.0004、0.0006、0.0008，均选中 0.0004。三组模型、数据与每个学习率的设备相同。

|B 末点|整体|Common|低频首见|首见组内|低频重复|累计更新 / 完整进程秒|
|---|---:|---:|---:|---:|---:|---:|
|原生 n4|4.21306|3.64861|6.79345|5.42010|5.06230|20.31 / 79|
|输出头行间共享二阶矩 c4|4.20519|3.65610|6.74400|5.36965|4.91460|20.44 / 77|
|输出头延长记忆 b4|4.18391|3.64202|6.72041|5.35445|4.75746|20.47 / 79|

b4 两个末点相对 n4 首见分别低 0.06398、0.07304，末点四项均胜原生四档。c4 的 Common 末点高 0.00749。原生 1536 步门槛在下一点自身失守，不能用作节省比例的分母。按原生 1792 步四项门槛，b4 和 n4 均在 14,680,064 目标达到，16,777,216 确认。可观测节省 0%，并不排除测点之间的微小差异。选择同一 DEV 上的赢家仍需外部检验。

### 5.2　反馈如何进入专家

1. [E125](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e125-out)、[E127](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e127-out)、[E134–136](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e136-out)。削弱路由边界样本、强化新读入的部分，均不能稳定改善首见和重复。按专家记录实际词数减模型预期也未过线。若给六个真实更新供选择，受体自己的误差能预告持久收益。这一步依赖训练答案。
2. [E137、143](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e137-out) 与 [E138](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e138-out)。跨头重配在高率档首见低约 0.0404，重复高约 0.6705。把 W1 写入偏向刚帮到自己的专家，分歧率从 43.85% 到 68.18%，首见和重复分别高 0.00514、0.03647。单次获益不能直接作为下次强化该专家的奖励。
3. [E140](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e140-out)、[E142 实测](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e142audit.log) 与 [E144 归约核验](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e144-out)。两位 FFN 输出算完再配权未通过。用上一个位置两位专家的输出差，结合现在已看到的词调节下一层 K，从头训练首见低 0.00911，重复高 0.04521。改 Q 的首见反高 0.00636。恒零附加张量也能通过范数归约舍入使第 13 步权重分叉。单次小差异不足以锁定机制。
4. [E145 计划](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e145) · [同优化器配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e145nextqa.csv) · [输入对照](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e145inputsqa.csv) · [空操作核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e145zero.log)。用原有 57 组参数和 Adam 状态先学公共任务，再零初始化接入修正，保留原范数归约次序。E70a2 种子 2841，训练 A，行号 [430000,495536)。每臂 0.0004。下表仅列已封存结果。

|A 末点|整体|Common|低频首见|低频重复|
|---|---:|---:|---:|---:|
|原生 E129n4 与 E145z|4.203042|3.639159|6.789768|5.015075|
|专家响应调 K，a|4.202921|3.639240|6.789087|5.013166|
|错开与词表行的对齐，t|4.202921|3.639214|6.789200|5.013229|
|直接传上一位置残差，i|4.201902|3.638041|6.788841|5.012613|
|[仅词表行 w](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e145w/curve.json)|4.202709|3.638657|6.790402|5.014191|
|[改 V，v](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e145v/curve.json)|4.203026|3.639089|6.790248|5.014124|
|[改 FFN 门输入，r](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e145r/curve.json)|4.203057|3.639054|6.790458|5.014746|
|只延长输出头记忆，bn|4.173692|3.631872|6.712465|4.736716|
|同一优化器加专家响应调 K，ba|4.173819|3.631988|6.712646|4.736861|

a 与 t 的整体差约 0.00000013，i 四项都优于 a。bn 加 K 后首见反增约 0.00018。追加第 1792 步 ba 对 bn 的首见改善 0.001633，仍小于 0.002，末点反向。修正多 1,280 个训练参数。bn 与 ba 在本地共享设备分别累计更新约 77、87 秒，并发负载不同。没有独立路由收益，也没有同质量提速依据。

### 5.3　E146 有待裁决

[事前假设](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e146) · [训练实现](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e146_transfer.py) · [预检](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e146pilot.log) · [零修正核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e146zero.log)

- **前向读取。** 保留原生公共 K。第五层把四个方向的加权修正加到旋转前的 K，只执行一次注意力。读门从已有 FFN 门的权重副本起步，输入为第一次归一化后的残差。部署可以把训练统计折成固定方向，尚未证明有部署加速。
- **功能分发。** 普通训练 CE 学习本批该怎样组合此前批次形成的修正。训练主干不接收本批答案作为输入。没有逐位置保存历史梯度，也不展开各层的专家组合。
- **参数写入。** 反向时把每批已中心化的 32 维投影与源端 K 梯度的负交叉积归一化，更新一张 32 × 256 的指数平均表。下一批才能读到。多 1,152 个可学习参数和每层 32 KiB 的历史表，另有投影和门副本。这里利用了一阶更新近似，未直接测得另一篇文档的真实长期净收益。
- **创新边界。** 先例已有梯度分组、快速权重、嵌套计算与反事实路由，见 [N11a 讨论](../../../research/small-model-moe/main/explore/1217_unet_moe/log.md)、[E146 近邻工作](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e146)。可区分的预测是，跨文档对应关系本身会使后到样本学到更好的分发，而且超过固定等参数方向、打乱文档对应、无条件读门和同优化器原生。主臂尚未完成，不能将这个预测写成方法贡献。

<a id="pause"></a>
## 6　暂停现场与验收状态

核对时间为北京时间 2026 年 12 月 20 日早晨。只读核对已有记录，没有发起新的训练、重试、补验或清理。

**中断时间。** 主会话原始记录在 03:10:04 后出现空档，下次活动为 06:54:52。03:10:04 最后一个可见 Codex 周用量记录为 72%，没有触发限额标记。E145c、E146a、E146m 的最后日志时间分别为 03:11:20、03:11:20、03:11:18。当前容器 PID 1 起于 03:12:14。原进程和训练之后均没有继续运行的证据。时间顺序与执行环境重启相符，无法确定根因。协作编码有 [Neon 额度与 Sol 接续记录](../../../.research/runtime/collaborative-coding/CC-FF9B08139B/handoff.md)，该事件早于训练，不能解释为 Codex 主会话额度耗尽。

**远程。** 本线归档的 E 系列 32 份最近状态回执全部终态，27 成功、5 失败。未发现本线仍在跑的作业。只按本线回执判断，未变更共享平台上其他任务。

|E133 作业，各一张 5090 Spot|平台终态|实际记录|
|---|---|---|
|[pt-kd7zlk03](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/e133j1/latest_status.json)|失败|[工作节点](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/e133j1/workers-1797705193.txt) 为 Deleted，未有有效训练步|
|[pt-0zcnosca](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/e133j2/execution_certificate.json)|成功|原六臂，0.0004 和 0.0008，各三种优化方式|
|[pt-bt5b1hjw](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/e133j3/execution_certificate.json)|成功|只补首个未运行的六臂，0.0002 和 0.0006。03:08:12 转成功|

E133 已封存并登记 12/12 条，每条有 step3072.pt 和 final.pt，均有独立重载核对。没有待恢复的 E133 训练。E131 已封存 8 条，E132 新增对照已验收。不要重复提交。

**本地。** 当前未发现 E145、E146 训练进程。绝对步从 2048 起，下表把训练日志、评估与恢复点分开。评估数组无法用来恢复优化器。

|轨迹|最后能确认的状态|能否用作结论或恢复点|
|---|---|---|
|[E145](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e145_stage.py) z、a、t、i、w、v、r、bn、ba|9 条均到 4096，退出码 0，完成清单、重载与登记齐全|可用于上表。每条保存 3072 和 4096。未声称所有预案分支均完成|
|[E145c](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e145c.log)，仅按上下文和响应差调门|日志 2880，新增 832 步，末次 [DEV](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e145c/curve.json) 为 2560|中断，无本臂权重或优化器恢复点|
|[E146z](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e146z/manifest.json)，保持表更新但修正乘零|4096，封存登记。2048 行训练、8 次评估和两个恢复点的 57 组原参数及 Adam 状态逐值相同|通过工程等价核对。另三条为 8 步预检，均不计为方法结果|
|[E146a](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e146a.log)，真实对应的主方法|日志 2944，新增 896 步，末次 [DEV](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e146a/curve.json) 为 2560|中断，无本臂 3072 或最终检查点。不能把日志步号当作续训点|
|[E146m](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e146m.log)，按文档错配|训练和 [DEV](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e146m/curve.json) 到 4096。目录有 step3072.pt 和 final.pt|缺 finish.json、manifest.json、退出与登记回执。文件存在，未证明可恢复，不纳入胜负|
|E146s，固定等宽表|没有运行日志或结果目录|未见启动证据。其余预案未据此判定|

<a id="resume"></a>
## 7　保留资产和重启入口

[主研究日志](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md) · [早期真实训练](../../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md) · [读取研究](../../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md) · [既有图表](README.md) · [代码入口](../../../Projects/small-model-moe/code/1217_unet_moe/v5/) · [结果根目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/) · [核验根目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/)

- 公共父模型 [2841](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e70a2/train/) 与 [2842](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e70b/train/) 均以第 2048 步为本线续训起点。[训练流 A](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e129_stream_430000.json) 和 [训练流 B](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e129_stream_495536.json) 对应不同语料。保留 [E145 输入](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e145_assets.json) 和 [E146 输入](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e146_assets.json)。
- 标准对照为 [A 原生](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e129n4/)、[A 延长记忆](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e145bn/)、[B 原生](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e133n4/) 与 [B 延长记忆](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e133b4/)。这些是对照结果。新分支要保持相同起点，不能拿对照的末点代替公共父模型。保留 [E117 两组供体之一](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e117bf/) 和 [另一组](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/e117cf/) 的逐窗存档供核对。
- **仅在明确重启后考虑。** 第一优先核对 E146m 的两份文件能否重载并通过原协议，保留现有目录。E146a 若仍需回答主问题，只能由父模型另起独立目录并复核前段。先比较真实对应、错配、静态表和空操作。若三种实质修正没有稳定差别，停止把该表解释为功能分工。若真实对应有独立优势，再配对强优化器、换起点并验证跨文档保持和实际开销。E145c 优先级较低。上述建议均未执行，没有排队、自动续训或监控任务。

