# H23　哪些原本较弱的 K 方向变强并影响预测？

[承接 H22](../H22_common_update/anchor_cn.md) · [协议](../../../experiments/10_loop_mechanisms/E23_spectrum/protocol.md) · [实验日志](../../../explore/1223_spectrum/log.md)

## 1. Problem Definition
星宇要用完整谱解释恒杰同一阶段内的 KV 复用。要判断沿用旧方向能否保住模型用来区分数学、物理及具体主题的逐词线索。承接[睿钧的三问](../../../../../../daily_research_reports/1223/kv_overlap/会前对接逐段解读.md)。
## 2. Physical Priors
同一阶段共用投影可产生相同方向。相同方向可以在不同词上承载不同线索。相同方差也允许系数反号。
## 3. Falsifiable Hypotheses
H1 两次写入持续使用一部分高方差方向。若重合不超同维随机就不支持。
H2 部分原来较弱的方向增强了原有逐词信号。若只增加方差却不能在留出数据上同位放大，不支持这项解释。
H3 从小到大的方向对主题和低频词预测更重要。若配平注意力后方向相反或问法反转，不支持固定分工。
## 4. Mathematical Model
逐头令 X,Y 是同语料、同位置的前后 K，去均值后右奇异基为 U,V。M=(UᵀV)逐元素平方。M 行列和均为 1。固定 U 后按各列 var(XU)、var(YU) 的相对名次分组。比较留出词位上系数斜率、相关和方差。注意力按原位置旋转后再计算。保持值分支，削弱分组打分并观察答案分差和下一词损失。
## 5. Computational Realization
同一模型每段两个读者给同一版 K,F，分别从各自正常输入出发。H1 查全部方向及能量，H2 查匹配位置和错配，H3 查预测。只重算受影响的后缀。见协议。
## 6. Minimal Falsification Tests
随机基、错位、时序因果、原模型同值、提示与选项对调、重抽题族和文档。
## 7. Current Evidence
[E22 的六档截断结果](../../../explore/1223_common_update/depth_geometry.csv)没有覆盖完整方向配对。新证据见 E23。
## 8. Claim Boundary And Next Decision
大、小指相对奇异值。弱方向变强不能直接证明形成新语义。只有方向与系数都能保留预测，才考虑做旧值回填的直接检验。科学裁定由星宇保留。
