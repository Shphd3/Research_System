# 12 月 22 日　V7-Full d384

[问题](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [测前预测与设计](protocol.md) · [构建和核验](../../../../../Projects/small-model-moe/code/1222_v7full/) · [执行凭据](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/) · [首步与续训状态](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/continuation.log)

星宇在侧对话追加授权一组逐轮写入并融合历史 V 的 D，不动 A、B、C 及 Reuse。两池均绑定，原池 share-cluster 规格可用，闲置数量未知。代理下资源查询 EOF，改仅对本次平台请求直连后核实挂载和规格。另一池从工作空间绑定核对规格。系统 Torch 缺少 flex_attention，按原训练挂载的 2.8 依赖重新做 CPU 初始化核对。保留失败回执。

模板在创建前要求验证首步。将同一训练串行分为首步检查、核对后从该断点继续两个调度段，使用相同源码和目录，首步写完原生断点即退出。未触发远端的首次预检由 full.precheck-blocked 保留。

[执行凭证](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/certificate.md)　首步 om-mb55u5bt 于 15:39:59 UTC 提交。逐项核验共有参数一致，Full 291411966 参数，首批一致，11 个存权节点。

15:44:59 UTC 首步仍在排队，原池空闲 Reserved 归零。15:45:30 UTC 本次续训入口开始等待首步文件，窗口上限 3 小时，截止北京时间 12 月 23 日 02:45:30。该入口只衔接此训练一次。断点未通过或调度未完成均不得视为续训已提交。程序重建比对及 158 个入口检查通过。平台状态以 [执行凭证](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/certificate.md) 与 [续训回执目录](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/) 为准。

[正式续训记录](../1223_v7aligned/log.md)　首步成功。原续训创建请求在平台解析时失败，错误码 65，改用同一命令重提。
