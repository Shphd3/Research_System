# E01 冻结长程推理体检

**认识更新（AI 解读）。** 同一组表征可以重复覆盖局部步骤和依赖边，仍缺乏多步组合比置换更独特的证据。ProofWriter 的可核验步骤显示两模型共同失败 29 处。远端真前提和匹配非边的比较中，Attention 剩余谱相对 Top 10% 没有跨模型稳定优势，功能词偏向随模型换向。0.6B L13 主方向的投影能量约 99% 来自首 token，显示所谓共同主轴对取样位置敏感。[Round 1 报告、判决与案例](../../../explore/1130_long_range_reasoning/round1_long_range_report.md)

- **执行范围。** 两个冻结 Qwen、两个独立面板。ProofWriter 150 题、OpenThoughts 30 条。4 组回放、34 个面板／模型／层表征文件，参数谱仅在原生全 Attention 层重算。
- **错误与对照的边界。** ProofWriter 留出步骤正确为 150/205 和 162/205。OpenThoughts 的 46 个原文算式续接探针均答对，独立代码提示各有一次留出失败。后者没有对应的原轨迹失败 query。
- **下一项判别（AI 提案）。** 在正反答案已知的同一道题上，替换远端金标前提和匹配无关边，比较模型的答案相对概率对哪种替换更敏感。该结果将决定是否值得把静态谱切片推进到因果干预。

[问题 Anchor](../../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](protocol.md) · [Detailed](detailed.md) · [实际执行与恢复日志](../../../explore/1130_long_range_reasoning/log.md)
