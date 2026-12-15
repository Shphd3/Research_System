# E03 · 跨轮历史读取的坐标匹配

[Anchor](../../../problem_anchors/10_loop_mechanisms/H03_past_kv_alignment/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

R4 模板长间距 256 提示上，直接换深 Key 答案优势 −0.076 nat，拟合对齐后 +0.065 nat。真事实的尾部区间跨零。K1 真答案、替代段落标签和重复模板的基线均接近随机。六个旋转的合成地址命中从 3.0% 恢复到 98.4%。

## 实际比较

自然 Q 固定在 R4/K1 第 1 轮。K1 PopQA 用 2,000 步，模板用 3,000 步。真实候选根据本模型实际 tokenizer 定位，剔除候选含 UNK 或缺少另一顺序，两者共用所有候选位置。拟合仅用常见训练侧事实的同词位，岭率为深 Key Gram 对角均值的 2%。只在锚位及回答后缀改变严格历史位点，测试无标签信息回流。模板长间距包含无关句。

## 证据

[evidence_r4 · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4/metrics.json) · [evidence_k1 · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_k1/metrics.json) · [evidence_k1_passage · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_k1_passage/metrics.json) · [evidence_r4_copy · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4_copy/metrics.json) · [evidence_k1_copy · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_k1_copy/metrics.json) · [synthetic_review · H03.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H03.json)
