# Narrow896-SharedFine 的实际训练与留出测量

在原版 A0 的同一串预测目标上训练一个残差更窄、专家更多的学生。想知道总参数近似相等时，学生能否更早学会稀有目标词，并守住总体语言建模质量。本记录对应一次仍可继续的正式轨迹。后续训练状态可在组会页按最近读数时间查看。[所属 Anchor](../../../problem_anchors/01_conditional_capacity/anchor_cn.md) · [冻结协议](protocol_cn.md) · [组会 HTML](../../../../../../daily_research_reports/1129/meeting_report/narrow896_shared_fine.html) · [English](detailed.md)

**首个完整评估。** 精确 5 亿训练 token 后，候选的总体、稀有词和低频 SAE 损失分别比 A0 高 0.00454、0.02974 和 0.02004 nat。单条训练轨迹继续读取后续共同网格。[阶段 Summary](summary_cn.md)

## 两臂学的是什么

两臂均用 8 层因果 LM、同一 Qwen tokenizer 和下一词交叉熵。A0 在宽 1,024 的残差上从 8 个宽 1,536 的专家选 2 个。候选在宽 896 的残差上从 16 个宽 960 的专家选 4 个。前四层可选全部专家，后四层让同一条前缀同时在 4 个上下文专家中选 1 个、在 12 个细节专家中选 3 个，四项用学生的原始概率联合归一。每个上下文专家都可与同一套细节专家组合。实际的上下文专门化和跨组调用由联合计数检验。这条训练的路由与损失只依赖学生前缀和真实下一词。0.6B 教师参与另一组冻结表征及损失诊断。[模型代码和依赖自检](../../../../../../Projects/small-model-moe/code/narrow_residual_moe/README.md) · [教师诊断](../../../explore/1128_feature_grouping/log.md)

| 预算 | A0 | 候选 |
|---|---:|---:|
| 残差宽度／单专家中间维度 | 1,024／1,536 | 896／960 |
| 总参数 | 507,988,992 | 510,608,256 |
| 每个位置参与计算的专家参数 | 75,497,472 | 82,575,360 |
| 每个完整预测目标的线性层前向乘加 | 281,477,120 | 262,864,896 |

总参数增加 0.52%，词表头与注意力投影变窄，专家部分活跃参数增加 9.375%。线性乘加排除了注意力的序列点积、反传和派发。实际有效 token/s 单独报告。对照共同改变了宽度、专家粒度及可达组合，不能据其拆出各因素的单独贡献。

## 数据、初态与执行

DCLM 母视图有 2,419 个训练文件，共 302,089,493,820 个 token。实际数据加载复用 A0 的 30,000,000,000 个原始 token 上限和样本顺序。每常规更新有 128 条序列、每条 2,048 个有效目标。里程碑末批按相同掩码截断到精确 token 数。50B 是有效训练呈现量上限。初态来自历史 A0 的随机初始化，拷贝公共坐标和可对齐的专家单元，逐值核实 444,490,624 个参数。剩余 66,117,632 个按 A0 的原分布初始化。零 token 时同一 32 序列验证上的总体 NLL 为 A0 12.12890、候选 12.11471。[数据指纹](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/data_identity.json) · [初态与预算核对](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/evidence/local_cpu_check_final.json)

实验名 Narrow896-SharedFine，ACP 作业 pt-v6jhgli9。配置摘要 1d7799f4fd0f86a6aeac18c06c7bc696cf37e3cee3de0dcf2df4f1b6836f1baa，release 摘要 23ab06264112f2d59289bfd2d846702a9a39fa0367c1503603e25c866e713575。北京时间 11 月 29 日 01:50 提交到 share-space / share-cluster，资源为 reserved 的 2 节点 × 2 张完整 H100 80GB HBM3。两阶段 worker 日志给出四个 GPU 身份与跨节点 GDRDMA。第 1、2、3 步累计 262,144、524,288、786,432 个有效 token，训练 NLL 为 12.12035、12.11347、12.10363。第 3 步保存 6,127,891,042 字节的完整训练状态和四个 rank 的 RNG。相同作业内的新进程从该点恢复，四份回执逐 rank 核对了游标、学习率与 RNG。恢复段第 23、24 步的训练 NLL 为 11.45144、11.44350。训练、评估、恢复各有独立的持久记录。[提交回执](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/acp_receipts/submit-1129-narrow896-shared-fine-20261128T175003Z.json) · [恢复证据](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/evidence/startup/) · [实际 worker 日志](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/coord/formal/node-0.log)

## 怎样比较预测质量

01:45 北京时间完成首批合成的共享、私有和冲突条件，01:50 提交了已固定的真实配置。等总参数的宽度交换、0.6B 教师在学生原生损失上的独立复核、冻结 A0 输出投影及其尺度对照，在训练持续时完成。这些读数用于解释首轮结果和决定下一项消融。

小验证每 1,000 步取同一 32 条序列，共 65,536 个目标，读早期总体质量。主评估在精确 0.5B、1B 和 3B 有效训练目标上取同一冻结的 1,024 条序列，共 2,097,152 个位置。稀有目标词按训练词频分档，面板含 428,104 个稀有词位置。低频 SAE 档按每个位置的正激活事件数加权，事件总数 2,869,652。三项 NLL 各用自己的分母。两臂在相同位置逐词比较，按完整序列配对重抽 2,000 次，同时重算分子分母。区间反映评估序列的抽样波动。本轮每种真实配置各一条训练轨迹。[冻结对照与分母](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/evidence/a0_exact_evals.json) · [评估实现](../../../../../../Projects/small-model-moe/code/narrow_residual_moe/heldout.py)

同质量判据预先取历史 A0 在 1B 的总体 NLL 3.7794263552、稀有词 NLL 6.2767029266，两项须同时达到。在共同实测的网格上记录首次观察到达标的 token 数，暂未达标记右删失。训练 loss、早期小验证、满面板同 token 差和同质量 token 比各回答不同问题。

### 2.62144 亿训练目标的小验证

前 1,000 步的全局样本编号摘要、有效掩码摘要、步号、有效 token 和学习率逐步一致。这五列按更新顺序串联后的 SHA-256 在两臂均为 0d70d6f94b51effc8e8bb4a4c1f7bee7d0bf156f8c5781125a0ffdc5c3197a00。第 1,000 步后，32 条相同序列上的总体 NLL 为候选 4.5678612、A0 4.5322847，候选高 0.0355765 nat。两臂各有 65,536 个验证目标。该小验证只保存聚合量，全量冻结面板另有逐序列配对区间。[候选小验证](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/validation.jsonl) · [A0 小验证](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/runs/formal/validation.jsonl)

### 实际怎样调用细专家

用同一批冻结的 32 条 EVAL 前缀、每条前 256 个位置，回放四个深层的真实学生路由。对每个细专家，统计它与四个粗专家同位置出现的分布，计算该分布的熵并取指数，得到 1 至 4 之间的“有效粗类数”。再按各细专家的实际调用数加权。对照在同一个前缀偏移跨序列打乱粗专家身份 128 次，每次都保持两边的精确调用计数。第 3 步自浅到深分别为 3.69、3.54、3.53、3.70。第 1,000 步为 3.79、3.75、3.67、3.63，对照为 3.96、3.99、3.97、3.98。此时各层全部 12 个细专家均实际接收四种粗身份，最集中一个细专家有 64.2% 的调用来自同一粗身份。早在第 3 步就能观察到跨组访问，某个细专家是否承担了跨语义相同的预测功能仍须另外检验。[第 3 步](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/representation/candidate_routes_step_00000003.json) · [第 1,000 步的联合计数](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/representation/candidate_routes_step_00001000.json)


## 精确 5 亿目标的完整配对结果

| 评价量 | 分母 | A0 | 候选 | 候选减 A0 | 95% 配对区间 |
|---|---:|---:|---:|---:|---|
| 所有下一词 NLL | 2,097,152 词位 | 4.112937 | 4.117475 | +0.004538 | [0.003336, 0.005758] |
| 稀有下一词 NLL | 428,104 词位 | 6.960545 | 6.990283 | +0.029738 | [0.025567, 0.033743] |
| 低频 SAE 激活加权 NLL | 2,869,652 次事件 | 3.946827 | 3.966870 | +0.020043 | [0.017378, 0.022729] |

每个区间使用相同序列配对复算，正差表示候选较差。逐词损失两臂都是 FP32。原始 EVAL token SHA 为 bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097。历史 A0 的逐位置文件 SHA 为 52df95740bfa307336b607d696fcc9fe3a30039dfc5a1b9918b5bf0dcb569911，候选为 e4b69f6500679022aa36c8a0df7a71cea2d694a125dbc330d3b26a9cbb1ad780，完整结果 JSON 为 ca91dd1f19277a75646915104e9877bec8bd441c41937fa3c8aa010495db6f81。评估前后负载偏置逐层相同。以第 1,908 步为界，预定的 A0 1B 双质量阈值尚未达到。后续 1B、3B 的比较将继续回答该问题。[完整结果](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/eval_001908.json) · [独立复算与全部更新核对](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/evidence/paired_500m_verification.json)

载入该点完整模型，在原 32 × 256 个位置回放。后四层实际有效粗类数为 3.694、3.694、3.623、3.585，与保持精确边际的乱配 3.972、3.997、3.978、3.981 相比，各层均有选择偏好。所有层的全部 12 个细专家都有过四种粗身份。观察到跨组调用与当前质量落后可以同时成立。末 50 步各深专家负载为其均衡目标的 0.981 至 1.015 倍，未丢弃路由。检查点包含完整模型、优化器、数据进度与四份 RNG，state.pt 为 6,127,891,362 字节。父会话从实际文件独立得到 SHA-256 17582630550a9bac6b080f2099acbcd939ac8f15c82320614c9fcebf67fd2835。此存档已经冻结加载，第三步存档另做过训练恢复。[里程碑清单](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/milestones/token_000500000000/manifest.json) · [逐层路由计数](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/representation/candidate_routes_step_00001908.json)

## 到精确 5 亿目标的实际成本

第 1,908 步末批两臂都恰有 91,392 个有效目标，累计 500,000,000。前 1,908 步的步号、累计 token、全局样本编号摘要、掩码摘要和学习率按原顺序串接，两臂得到同一个 SHA-256，ab839d14c6b91d81572bd4f030ed7c864f862bc2d42e505943a614754d3a3075。小验证候选 4.0278582、A0 4.0262105，相差 +0.0016477 nat。

从第 3 步结束到第 1,908 步写出训练指标，两臂各处理 499,213,568 个有效目标。A0 训练计时为 4,788.45 秒，候选恢复段为 5,650.89 秒，折合每秒 104,254 与 88,342 个有效目标，分别为 5.32 与 6.28 GPU·小时。此区间包含期间日常开销，终点随后的 0.5B 存档和完整留出评估单列。按训练报告的设备峰值，A0 分配 37.53 GiB，候选分配 41.85 GiB。A0 使用单节点四卡，候选使用双节点各两卡。同时改变架构和设备拓扑时，这 15.3% 的实测吞吐差不能分摊到某一个因素。[历史设备与作业](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/README_cn.md) · [候选逐步耗时](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/metrics.jsonl) · [A0 逐步耗时](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/runs/formal/metrics.jsonl)

## 复用入口

训练依赖的稳定资产包括 dclm_pair_v1、tokenizer_qwen3_0p6b_base、checkpoint_moe_baseline_dense_aligned_initial_20261030 与 dataset_teacher_routing_dev_eval_20261109。第 3 步恢复点为 checkpoint_narrow896_sharedfine_step3_20261129，精确 5 亿目标的模型、评估和路由回放为 checkpoint_narrow896_sharedfine_500m_20261129。研究者可提前停止作业，正式训练预算上限是 50,000,000,000 个有效目标。执行目录保存逐步 JSONL、TensorBoard、完整检查点、逐位置损失和配对区间。[执行根](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/) · [项目代码](../../../../../../Projects/small-model-moe/code/narrow_residual_moe)
