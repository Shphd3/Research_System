# V7 初始值读出复用，单卡从头训练

[主问题](../../problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md#joint21) · [构建与启动](../../../../../Projects/small-model-moe/code/1221_readout/) · [执行目录](/data/250010109/MoE_Router/experiments/1221_loop_train/readout5090)

12 月 21 日提交前。用户指定 5090-1-spot，授权仅本次单卡从零试训，shphd-lite-0911 叠加 Torch 2.8 cu128。与 E170 续训分开，不载入任何训练权重。DCLM dclm_gpt2_v6_long_20261219 与 hrj_gpt2_tokenizer_1219 已严格检查。沿用 1220_pair/d384 的 Base、seed 42、10B 原学习率日程前段、AdamW/Muon、全局 128 行、微批 8 累积 16、1024 上下文。两个 291350366 参数模型从相同随机权重起步。复用版仅在 L3/6/9 接收 L2/5/7 未门控且不断梯度的初始值读出，保持同一 mask 与 KV 版本，融合路与专家路不改。首步检查有限性、更新、计数、TensorBoard 与存取，重载至 10 步对齐全部输入后每 250 步交替，至每臂 2000 步即 261888000 有效目标。首步或匹配失败则停止。保留每臂滚动状态及 2000 步权重、JSONL 和 TensorBoard。
 
AI 假设，重复的初始值聚合可省下实测时间且基本保留预测质量。以 1500、1750、2000 步相同验证前 1024 行平均 CE 差 ≤ +0.002 且去各段首步后中位步时改善 ≥ 1% 作为值得复验的探索判据。记录完整时间及吞吐，若无提速或明显退化便不扩大。仅一个种子早期轨迹，不能证明全程获益或 Router 改进。

20:56:09 北京时间，提交 [pt-25ituuut](/data/250010109/MoE_Router/experiments/1221_loop_train/readout5090/acp_receipts/submit-v7-rawpair-1221-20261221T125606Z.json)。[执行回执](/data/250010109/MoE_Router/experiments/1221_loop_train/readout5090/execution_certificate.md) · [代码快照](/data/250010109/MoE_Router/experiments/1221_loop_train/readout5090/src/v7_arch.py)。20:58:44 Worker Pending，尚无首步。已有三种架构与 E172 对照在[当日索引](../../../../../daily_research_reports/1221/README.md)，不含这次新训练。

## 12 月 22 日　H100 单卡配对重试

[原始失败日志](/data/250010109/MoE_Router/experiments/1221_loop_train/readout5090/acp_receipts/pod/v7-rawpair-1221-20261221T151939Z.log)与[平台终态](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/precheck/orig.json)均确认 pt-25ituuut 已失败。5090 上的 torch._grouped_mm 只支持计算能力 9.0。复用臂只有初始化，基线尚未启动，未产生有效训练步和断点。用户授权用一张 H100 Reserved 重提。核过账号下任务，无同方案活动副本。两个池均有对应型号及挂载，01g-02 有 WAIT_QUOTA，share-cluster 可查单卡规格，空闲量未知。只选 share-cluster。未改变既有长训。

[继承的方案与本次授权](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/plan.md) · [启动脚本](../../../../../Projects/small-model-moe/code/1221_readout/launch_h100_1222.sh) · [预检](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/dry.txt)。原数据和分词器用原 catalog 严格读取通过。保留源文件摘要与全部对照，改设备检查，首步验证后才继续。适用上文的质量与步时联合判据。控制设备后若重读收益超过节省成本，不支持在该设置扩大复用。本次只承接启动核查。

北京时间 10:52:16 提交 [pt-ufot2l0m](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/acp_receipts/submit-v7-rawpair-h1-1222-20261222T025214Z.json)。[执行证书与启动证据](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/execution_certificate.md)。首查 STARTING，Worker Pending，已逐项核对所有者、单卡 Reserved 规格及实际启动脚本。

10:55:19 启动观察结束。[平台 STARTING](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/025519.json)，[Worker Pending](/data/250010109/MoE_Router/experiments/1221_loop_train/readout_h100_1222/025519.workers)。还没有首步、训练损失或可估时吞吐。保留本次调度，后续查同一 ID。

12 月 22 日 11:13，星宇明确只需复用版。短跑两组已通过首步和第 10 步对齐。保留旧断点，停止此配对。[平台终态](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/pair_terminal.json)与[已释放节点](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/pair_terminal.workers)。改为[只训练复用版](../1222_v7reuse/log.md)。
