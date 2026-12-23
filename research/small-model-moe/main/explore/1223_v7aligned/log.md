# 12 月 23 日　V7-Full 续训与固定历史来源训练

[H19](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [原训练与预测](../1222_v7full/protocol.md) · [测前对照](protocol.md)

星宇要求续训 D 并直接提交后一组到 H100 Spot，不做独立 smoke。原 A 不动。D 沿用原单卡 H100 Reserved 和同一条轨迹。新增 E 只训练一次，同时用于 A、E 和 D、E 两个比较。本侧对话负责两项启动检查。

D 首步 om-mb55u5bt 于 16:07:01 UTC 成功结束，首批 130944 个有效目标，断点完整。原续训请求在创建前因平台响应新增 service_time_expression 字段失败，退出码 65。原入口载入环境时重置了本地解析端口。保留失败回执，以独立端口运行已验证的兼容入口。用户列表复查无正式 D、E。续训需复核同一命令、源摘要、数据摘要、优化器、采样器游标、随机状态和参数初始化。两组均保留首个实际更新的有限值、计数、日志和断点校验。

## 正式提交

- D 全历史。2026-12-23 00:20:12 北京时间创建 om-rnj41smk，单卡 H100 Reserved。[原首步与续训凭证](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/certificate.md)
- E 固定历史。00:21:36 北京时间创建 om-joaubf9j，单卡 H100 Spot。[平台与配方](/data/250010109/MoE_Router/experiments/1223_v7fixed/receipts/certificate.md) · [实现](/data/250010109/Research_System/Projects/small-model-moe/code/1223_v7fixed/) · [初始参数及所有层的来源核对](/data/250010109/MoE_Router/experiments/1223_v7fixed/receipts/verify.log)

两者均为 291411966 参数。E 从 D 的发布清单构建。唯一模型逻辑差异为在融合前屏蔽非指定历史来源。CPU 核对初始参数摘要、采样的前 128 行、首批字节摘要、模型设置及保存日程一致。两组均核验平台的实际启动命令、任务所有者、单卡资源、重试上限与配额。独立入口检查 158 项通过。未新增独立 smoke。

北京时间 00:22:48 复查平台，两项各仅一个正式作业，均为 STARTING，worker Pending。尚未核验 D 第 2 步或 E 第 1 步。平台未提供开跑时间。[D 调度](/data/250010109/MoE_Router/experiments/1222_v7full/receipts/162233-full.json) · [E 调度](/data/250010109/MoE_Router/experiments/1223_v7fixed/receipts/162233-fixed.json) · [资源池](/data/250010109/MoE_Router/experiments/1223_v7fixed/receipts/pool-final.usage)
