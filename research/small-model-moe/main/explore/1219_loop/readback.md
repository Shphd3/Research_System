# 深层缩成四个位置后，按位置回读能挽回多少预测损失

[H02](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [前轮重放](log.md) · [微型对照](micro.md) · [执行目录](/data/250010109/MoE_Router/experiments/1219_loop/readback/) · [代码](../../../../../Projects/small-model-moe/code/1219_loop/)

## 北京时间 12 月 19 日 10:46　跑前约定

星宇要求核图，在有可观测信号的小模型上比较尚老师直觉与恒杰实现。尚老师 12 月 18 日会议 10:00、10:32、13:44、14:22 提出少数粗表示回看浅层较多位置及位置对应。128 到 4 为例子。具体分组、Q、层位、池化和权重修正均为本次 AI 实例化。恒杰 [V6 源](../../../../../Projects/small_model/users/HengjieCao/code/loop/train_d3_v6_ceiling.py)第 249–291、374–393 行，保留位置，在相同位置上融合。同位置按层减来源已有 micro 结果，不能检验跨位置寻址。

**预测。** Pool 相对完整 V6 的新目标损失上升。Aligned 比 Pool 低。用同一 Aligned 权重改为读取下一组的浅层时，损失上升。竞争解释是平均池化已经足够，或模型只适应了自己训练时的读法。若 Aligned 不能胜过 Pool，不把错位敏感当收益。若两种四槽方案都输完整 V6，说明此次代价没有弥补。若胜负随种子反转则不称稳定，篇级区间跨零则保留不确定。原始论断与实测分开，研究者裁定。

**固定条件。** 共同起点为已训练 16,744,448 个目标的三颗 V6 d160 参数，种子 1213、1214、1215。宽 64 短训对照接近且排序会变，宽 160 已测得来源删除效应，故复用后者。三臂均从同一种子原参数各自新建 AdamW，全参短程适应，避免光看对旧权重的破坏。不能代表从头训练后的排序。验证使用同一行、同一目标。原始模型 10 轮，L0/1/2/4/6 写入，L6–9 共用最后一份缓存。每行只用前 256 词元，255 个输入，不超过局部窗口。按零基位置 0–127 的前缀正常计算；位置 128–254 的 127 个查询从 L6 开始改为读压缩前缀，新增位置仍逐个因果可见。首个受影响的目标为原始下标 129。

**三种方案。** V6 不动。Pool 将 128 位分成 4 个连续 32 位组，按组均值合并 K6 及 [V0, F6]，四个压缩位置加 log(32) 分数偏置。Aligned 在同组使用 Q6 的 31、63、95、127 位置各一个，各自对齐该组 K0，按头先 softmax 再对同 KV 头的两份查询概率求均。得到 V0 加权读出 R。用它替换整组的原始 V0 均值，融合支等于 mean(F6) + mean(g0) × (R − mean(V0))。均匀回读退化为 Pool。形成一次供 L6–9 使用。错位测试只让回读的 K0、V0 循环移至下一组；原深层索引、原组扣除的均值与其余项不动。固定 4 槽且不加参数，回读多一次计算。K6 缓存位置与临时存储、整机成本不同。

**预算与判据。** 只用本地现有 H100 MIG，最多三种子三臂各 96 步，每步 16 行，新增 391,680 目标。行序从训练行 32768 开始不回绕。预热 5 步到 0.00015，余弦到 10%，梯度裁剪 1，矩阵衰减 0.1。0、48、96 步评估验证前 128 行，每次 32,640 目标，同时分出 16,256 个受影响目标。逐对报告。三臂短测各 2 步，检查共同初值、有限性、因果、遮罩、退化情况、记录和快照。失败保留并按同配置修复，最长本地 40 分钟，不依结果加种子，完成后收束。无远程训练、无额度重置。并行时段不作速度结论。

主判断只用验证集第 1024 行以后的独立篇目。顺序取每行开头连续 256 位文档编号相同、不同于前 1024 行、文档不重复的前 256 行。共 32,512 个受影响目标。同一文档内先平均目标，再平均给定的三颗权重，用 10,000 次文档配对重采样、随机种子 1219 给百分位区间。原始 128 个未直接改变的查询同时观察。另分首 16 与之后 111 个查询。相同 Aligned 末步切换为错位读、均分池化，区分位置对应和训练适应。若错位有害也无法排除整体位置错配。预先指定完成三臂各三颗和上述评估为终点。若需节省时间先报首颗，保留完整结果。

数据 history_routing_gemma16k_dclm_reconstruction_1211 的[可读性检查](/data/250010109/MoE_Router/experiments/1219_loop/readback/inputs.json)。三个父模型 loop19_v6_{1213,1214,1215}_step_001024 [检查](/data/250010109/MoE_Router/experiments/1219_loop/readback/base.json)与[哈希核验](/data/250010109/MoE_Router/experiments/1219_loop/readback/input_hash.log)。主线程 01a288ff-da28-7651-aefe-c3ce4a9df39f 负责判断和验收，[Sol 交接](../../../../../.research/runtime/collaborative-coding/CC-C586A8CAA8/handoff.md)沿用 01a28905-4b61-7370-9194-8490ee1a61bd。

### 10:49 短测转正式

CPU 3 项单测和[独立逐头计算、前缀一致与四种因果边界](/data/250010109/MoE_Router/experiments/1219_loop/readback/counterchecks.log)通过。GPU 三个 2 步短测从同一 1213 起点出发，梯度有限，末步均有 8160 个新增训练目标。留出由 val_doc_ids.npy 筛得行 1028–1614 内前 256 个不同文档，原始行号及文档 ID 在 panel/selection.npz。输入 readback_single_doc_1219 [严格检查](/data/250010109/MoE_Router/experiments/1219_loop/readback/panel.access.json)。按约定顺序从父权重开始三组对照。独立反证指出错位同时会改变 K0 与 Q6 相对旋转位置。故不能仅凭该对照声称内容配对。

### 11:00　验收与初步研究判断

[离线图文](../../../../../daily_research_reports/1219/loop_readback/index.html) · [逐组主结果](../../../../../daily_research_reports/1219/loop_readback/tables/panel.csv) · [配对差](../../../../../daily_research_reports/1219/loop_readback/tables/contrast.csv) · [监控曲线](../../../../../daily_research_reports/1219/loop_readback/tables/curve.csv) · [事后分段](../../../../../daily_research_reports/1219/loop_readback/tables/distance.csv)。

完整 V6、直接平均、对应回读在受影响位置的 3 种子平均损失为 4.878846、4.884911、4.885511 nat。按事前判据，压缩会伤预测的预期成立。对应回读胜过平均的预期被反驳，差为 +0.000600 [0.000296, 0.000913]。三颗方向一致。同一已适应权重下错位减对应 +0.000095 [−0.000080, 0.000278]，不确定。仅前 16 个目标错位差 +0.001621 [0.000472, 0.002792]。关掉回读换成平均减对应 −0.000186 [−0.000366, −0.000006]。两种独立训练的前缀也有 +0.000301 的差异，训练后差距不能全归于当次读法。监控集受影响位置三臂末步均比起点高，不作从头训练结论。

回读相对原版在最初 16 与之后 111 个位置各多损失 0.03393 与 0.00274。前后差的事后篇级区间为 [0.02461, 0.03807]。前 16 个占额外总损失 64.1%，直接平均为 68.0%。按距离细分是事后描述，按相同篇级采样、按一基预测序号 1–4、5–8、9–16、17–32、33–64、65–127 分段。当前只能定位读取受损的位置，未定位信息源或词义。AI 建议下一步冻结同样权重，在四个 32 位组中只展开最近或最远一组，另外三组取均值，固定 35 位比较前 16 个预测。若最近一组无优势则反驳近期逐词细节优先。未执行，研究者待定。

[训练](/data/250010109/MoE_Router/experiments/1219_loop/readback/train.status)与[留出](/data/250010109/MoE_Router/experiments/1219_loop/readback/eval.status)全部完成。仅本机 H100 MIG 3g.40gb，未提交远程任务，未重置额度。[Sol 汇总交接](../../../../../.research/runtime/collaborative-coding/CC-65E284B79F/handoff.md)与前一次同线程。[代码哈希](/data/250010109/MoE_Router/experiments/1219_loop/readback/code.sha256)。训练与汇总 5 个单测通过。[验收](/data/250010109/MoE_Router/experiments/1219_loop/readback/audit.log)核对 864 步的进度与有限梯度、81 组标量、共同初值和 27 次严格加载。资产 rb19_{v6,pool,aligned}_{1213,1214,1215}_{0,48,96} 的清单为执行目录逐种子的 .catalog.json，[1213](/data/250010109/MoE_Router/experiments/1219_loop/readback/1213.access.json)、[1214](/data/250010109/MoE_Router/experiments/1219_loop/readback/1214.access.json)、[1215](/data/250010109/MoE_Router/experiments/1219_loop/readback/1215.access.json) 均通过严格可读性检查。重启后[复核](/data/250010109/MoE_Router/experiments/1219_loop/readback/post_restart.log)所有 27 份 SHA256，复算三表逐字节相同，距离表 12 行均核对。

复算使用 readback.py 的 --base 指向父模型，--arm 选 v6、pool 或 aligned，--data 指向原数据目录，--out 用新目录，其余参数默认。主表评估改用 --evaluate --base 指向各自末步，--data 指向 panel，--eval-rows 256，--out 为新 npy 文件。额外评估只用 aligned 末步，--arm shift 或 pool，分别存成 shift 和 off。按 rb_result.py --root 指向执行目录 --out 指向新目录汇总。
