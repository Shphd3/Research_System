# H19 训练检验　额外一次写入放在哪里

[原问题](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [冻结结果](../1222_stage_write/log.md) · [训练前约定](protocol.md) · [执行目录](/data/250010109/MoE_Router/experiments/1222_write_train/)

12 月 22 日。星宇授权两条训练轨迹，各单节点单 H100 Reserved，均按 V7 Base 10B 计划。优先提交 L8，再提交 L5。L2 复用既有 om-6s6pdxbf，平台 SUSPENDED，日志最后 61,095 步。没有复用读出训练和 unet2 的改动。pt-fod4h3zg 是独立任务，不改动。提交前查本人作业，未发现这两条在运行。

平台标准查询遇到新增返回字段。使用原执行入口和本次独立的本地兼容服务，只在解析响应时过滤额外的 service_time_expression，不改提交内容。两池均已绑定，share-cluster 有原样单卡规格，computing-cluster-01g-02 通过工作空间绑定另核单卡目录。实际排队以平台为准。为与 Base 相同选前者。

## 提交和对齐

12 月 22 日北京时间 20:34:14 先创建 C [om-0lw8p852](/data/250010109/MoE_Router/experiments/1222_write_train/receipts/submit-v7-write-l8-d384-1222-20261222T123411Z.json)，20:34:18 后创建 B [om-3r6dl8kr](/data/250010109/MoE_Router/experiments/1222_write_train/receipts/submit-v7-write-l5-d384-1222-20261222T123415Z.json)。两项均为同一正常调度级别。[执行证书及节点日志](/data/250010109/MoE_Router/experiments/1222_write_train/receipts/certificate.md)。20:35:39 两个独立节点都为 RUNNING。预约的两张卡均已到位。原版 A 保持暂停。

[生成程序](../../../../../Projects/small-model-moe/code/1222_write_train/build.py)从原 Base 机器上的完整源码指纹复制，唯有 pair_single.py 增加位置选择、标签与一致性断言。[本机预检](../../../../../Projects/small-model-moe/code/1222_write_train/verify.py)证明参数量均为 291,350,366，初始化摘要和第一次抽样的 128 行及输入字节相同。原 H19 的冻结判断追加导航前存档为 [anchor_prior.md](/data/250010109/MoE_Router/experiments/1222_write_train/receipts/anchor_prior.md)，与旧证据清单一致。

[权重节点快照](/data/250010109/MoE_Router/experiments/1222_write_train/comparison/checkpoints.csv) · [同目标数验证表](/data/250010109/MoE_Router/experiments/1222_write_train/comparison/validation.csv) · [脚本](../../../../../Projects/small-model-moe/code/1222_write_train/compare.py)。按同一行对应相同步号和有效预测总数。0 表示当时尚无该权重文件，验证损失空白表示未测。用 python Projects/small-model-moe/code/1222_write_train/compare.py 刷新快照，无自动轮询。权重节点 100、250、500、1000、3000、6000、15259、30518、45777、61036 在 A 已存在，终点 76294 只有 B、C 排有训练计划。原版最后记录的验证步为 61000，损失 3.10631，分母 1,047,552。三方共同验证从 250 步开始，不能把验证曲线当作每份独立权重的重评结果。

北京时间 20:37:20 [L8 首步](/data/250010109/MoE_Router/experiments/1222_write_train/run_l8/smoke.json)与 [L5 首步](/data/250010109/MoE_Router/experiments/1222_write_train/run_l5/smoke.json)通过。初始参数、数据摘要、首批、TensorBoard 与断点读写均已核对。训练继续。首次验证前尚无配对质量判断，首步训练损失不能替代验证数据。
