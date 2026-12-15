# 续接 · 哪项对照能推进历史细节保留问题？

Record: [1212-表征分析｜冻结语言模型的逐层表征与句内 KV 合并](memory.md)
Continues from: [1210 工作记录](../1210-小模型-loop-共享-kv-与上下文路由的冻结表征分析/memory.md)
Updated at: 2026-12-13T14:24:17Z | Status: CURRENT
Processed by: Codex (harness: Codex desktop; model: GPT-6)

## 从哪里接手

从[项目目标](../../../../research/small-model-moe/README.md)进入[三轮实验](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/README.md)。先看[最新图解](../../../../daily_research_reports/1213/E03/report.html)，再看[Anchor 第 7–8 节](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md)。原始组会 ZIP 仍在[第一轮每日记录](../../../../daily_research_reports/1212/README_cn.md)。

## 目前可复用的工作

- [E01 观察日志](../../../../research/small-model-moe/main/explore/1212_representation_geometry/log.md) 包含层间 CKA、固定故事、换人和换物。E01 Protocol 事后回填。
- [E02 日志](../../../../research/small-model-moe/main/explore/1213_qkv_interchange/log.md) 与[冻结方案](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/protocol.md) 对应本地 Qwen3-0.6B-Base 的定向替换。区分主头、事后扫描和规则题资格。[复算代码](../../../../Projects/small-model-moe/code/1213_qkv_interchange/README.md) · [原始回执](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/full/receipt.json)。没有在运行作业。
- [E03 结论](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/summary.md) · [冻结方案](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/protocol.md) · [失败与重试](../../../../research/small-model-moe/main/explore/1213_sentence_value_pooling/log.md) · [复算入口](../../../../Projects/small-model-moe/code/1213_sentence_value_pooling/README.md)。128 组正式故事和独立复核均已完成。

## 下一项决定

研究者要求短句、清楚的例子和真正能解释机制的示意图。沿用[项目规范](../../../../docs/report_writing_cn.md)。E03 的真实结果与手算例不同。AI 建议聚焦 L23 的位置差异。只换事实顺序的对照尚未执行。先确认它会改变哪一项共享决策。

## 持久文件

[12 月 13 日共享盘目录中的报告、图、结果包及校验](../../../../daily_research_reports/1213/README_cn.md)可直接复用。新交付物使用[项目保存规则](../../../../AGENTS.md#persistent-deliverables)，不得依赖临时下载目录。
