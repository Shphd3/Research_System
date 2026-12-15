# 1204 双路注意力独立 QK 路由预训练

## 2026-12-03T17:19:11Z

会话 01a23ce7-41df-7a71-9b66-17f4be32eaad。研究者要求先在本机验证附件指定的 8 层共享与特化双路注意力，再提交一条 2 节点各 2 张 H100 Reserved 作业，监督 40 分钟。与历史 R03 A0 对齐。实施和实际训练证据见 [执行记录](../../../..//research/small-model-moe/main/explore/1204_independent_qk/log.md)。

## 2026-12-03T18:02:32Z

本地功能与真实数据单更新通过，提交 pt-p1rkzhq5。两节点各两张 H100 Reserved。40 分钟监督结束时无正式更新，最后成功查询为 STARTING，两个 worker 均 Pending；已保留作业。恢复时先查询同一作业的最新状态，再读有效词元及 A0 对齐评估。[详细执行记录](../../../../research/small-model-moe/main/explore/1204_independent_qk/log.md)
