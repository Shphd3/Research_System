# E04 共享 Q/O 与通用语言保持训练

[问题](../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [协议](../../experiments/03_spectral_attention_training/E04_qo_training/protocol.md) · [E03 基线](../../experiments/03_spectral_attention_training/E03_entity_routing/summary_cn.md)

## 12 月 2 日　训练前预测

E03 分组对共享的差值区间包含零，共享 Q/O 的 Wikipedia 损失比原模型高 0.139 nat/词元。基于这两项结果，本次先取不需要族号的共享分支，加入与独立留出档案隔离的普通文本预测损失。若同预算后在关键编辑上保持读取，且通用损失退化缩小，值得继续多种子检验。失败的可能是六层秩 4 的调整余量不足，或保持损失与检索更新冲突。本轮要求本地 smoke、提交一份单节点四卡 H100 reserved，监看至真实四卡开始更新。首发只训练一个模型、一个种子，训练启动不作科学结论。

### 01:55（北京时间）　资源与配对评分预检

默认 share-space 已鉴权，share-cluster 保留单节点 4 张 H100、88 vCPU、960 GiB 的预留规格。P12 也有登记路径，当前身份查询未能解析其工作区。平台池在 01:53 和 01:55 显示 1 张空闲，尚无本轮运行分配。E03 的四份单卡作业不能作为单节点四卡训练证明。输入 Qwen、分词器、上一轮课程及实体档案已通过严格访问检查。独立评分从四份模拟分片恢复上一轮相同种子的真实输出，49,152 个实体预测及 13,824 个语言目标的同模型差值为零。原始稽核进一步确定，E03 的 72 个 Wikipedia 单位是分词后拼接的窗口，部分跨篇；本轮在原始文章层面隔离训练、开发、测试，再使用同一批测试窗口配对。正式训练尚待本地数值与恢复核验。

### 12 月 2 日　已完成本地 smoke，研究者暂缓提交

用户在确认选项中指定本轮先看附件 HTML 与核验结果，暂缓四卡提交。E04 基于真实 0.6B 的本地单卡分区 smoke、四进程 CPU 梯度等价及恢复通过，留有正式执行入口。没有创建 E04 远程训练作业。附件谱双路与 E04 是独立实现；附件为 Q/K/V 分两路，Q/O 分专家，原上传单文件与 ZIP 内原件哈希一致。已在 8 层 A0 和 28 层随机权重 Qwen 上验证可执行分支；在真实官方 Qwen L13 做了单层首奇异方向重放。默认 20 步从零秩起步无法自然通过第一次稳定抽取，Qwen 配置还需匹配的原生 cosine 检查点与训练数据。

[附件验证报告](/data/250010109/MoE_Router/experiments/1202_qo_training/attachment_audit/verification_cn.md) · [交互演示](/data/250010109/MoE_Router/experiments/1202_qo_training/attachment_audit/qkv_attention_cn.html) · [E04 单卡恢复](/data/250010109/MoE_Router/experiments/1202_qo_training/receipts/mig_resume_smoke.json) · [四进程梯度](/data/250010109/MoE_Router/experiments/1202_qo_training/receipts/ddp_smoke.json)
