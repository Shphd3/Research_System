# 12 月 15 日 · 共享计算与长尾学习

## 单头 Attention 的整块隔离和梯度干扰

[研究结论](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/summary.md) · [原问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_02_single_head_anchor.md) · [方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [开发补充](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/dev_extension.md) · [执行日志](../../research/small-model-moe/main/explore/1215_single_head/log.md)

[混训 640 步](single_head_results/early/index.html) · [延长到 2,560 步](single_head_results/long/index.html) · [完整表格索引](single_head_results/README.md)

四个开发世界。两张图用相同刻度，先对照单步损伤，再看持续学习 8,192 句普通文本后的差距。原起点未通过，确认世界保持封存。以下链接保留了执行前的手算和设计演变。

[切换 FEST 并复算一笔 X](single_head_review/fest.html) · [早期 O 方案图](single_head_review/comparison.svg) · [专家重合演示](single_head_review/index.html)

## 谁来学会例外

[打开交互报告](attention/1215_Attention拆分与长尾学习.html) · [下载复核包](attention/1215_Attention拆分与长尾学习_复核包.zip) · [离线使用说明](attention/README.md) · [120 组实测](attention/tables/matrix.csv) · [字段字典](attention/tables/README.md)

四种 Common 在真实 Q、K、V、O 上逐块检验。完整受控训练、真实问答与真实网页的分母分开。第三节切换分配方式，第七节重放同一镇不同职业的预测，第八节查看纯文本和有保护的选参。

- [研究问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/anchor_cn.md) · [事前方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/protocol.md) · [正式结论](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/summary.md) · [执行日志](../../research/small-model-moe/main/explore/1215_attention_update_allocation/log.md)
- [表征与证据](attention/figures/01-jim.svg) · [首次写入](attention/figures/02-retention.svg) · [空白词元](attention/figures/03-pc2.svg) · [等量对照](attention/figures/04-end.svg) · [自学比例](attention/figures/05-alpha.svg) · [信号和波动](attention/figures/06-signal.svg)
- [投影选择](attention/figures/07-sites.svg) · [厨师的预测](attention/figures/08-cook.svg) · [恢复旧答案](attention/figures/09-recover.svg) · [幅度对照](attention/figures/10-scale.svg) · [真实网页](attention/figures/11-web.svg) · [旧题保护](attention/figures/12-guard.svg)
- [代码和复核入口](../../Projects/small-model-moe/code/1215_attention_update_allocation/README.md) · [真实 O 接入](attention/method/METHOD.md) · [包内校验清单](attention/SHA256SUMS) · [Drive 报告](https://drive.google.com/file/d/1H2D17U0r_Uj0kxyxcnL7g4EVyIgNEQhp/view?usp=drivesdk) · [Drive 复核包](https://drive.google.com/file/d/1pT6Ov6EU30XE3QV6BR52S9wxetoFP8SE/view?usp=drivesdk)

## 先前的研究讨论

[原对话](chatgpt-conversation://6b1f7c54-2a80-83e8-8021-b49728e11203) · [第一轮研究报告](https://drive.google.com/file/d/1yowIsAY92A_iBxQki25PtTtsZsK5L_j9/view) · [V5 原推导](https://drive.google.com/file/d/1qBSNs4vY5yHXQRZ5dLb-dY8a-3DOYMgJ/view) · [问题 11](../../research/small-model-moe/main/problem_anchors/11_compositional_routing/anchor_cn.md)

- [两种分工给出完全相同的预测](two-ways-to-share.svg)。教学示例。固定路由并让专家权重和为 1。共享读出的分数由 +3 改成 −2，同时给每个专家补上 5。普通镇和例外镇的完整预测都不变。图中分数是为说明等式而设定的数值。
- [额外专家计算与长尾正确率](expert-cost-and-quality.svg)。按原对话最后一条回复第三节重绘。上图按每词元两层、每次选两位专家，把报告中的矩阵乘加数按等成本的输入和输出映射分段。下图为两个规则世界、三个种子的六对均值。未取得该轮逐次运行表，未独立重跑。25% 指额外专家矩阵乘加的降幅。

[文件校验](SHA256SUMS)

## Attention 拆分的双线工作安排

- [Agent 指令 · 合成自然语言与学习规则](1215_Agent_Prompt_合成语言中的注意力拆分.md)。控制证据读取与答案写回，验证四种公共定义和更新归属。
- [Codex 指令 · 四卡与真实文本](1215_Codex_Prompt_四卡真实文本注意力拆分.md)。在独立真实文本上核对同一组假设，定位 Q、K、V、O。两份指令起草时尚未启动训练。后续按研究者授权执行第二份，结果见上方 E01。
- [按词频比较能量与强激活](frequency-energy-L23.svg)。依据 [L23 Attention 输出原始分箱](../../research/small-model-moe/main/explore/1208_token_frequency_pca/figures/L23_attention_out.csv)的 pooled、all、PC1 复算。每档总能量为档内留出词位数乘平均标准化投影平方，分母为全部六档之和。强激活率的分母只取本档词位。参见[原任务口径](../../research/small-model-moe/main/explore/1208_token_frequency_pca/readout_cn.md)和[组内 SD-MoE 正式论文](https://proceedings.mlr.press/v306/huang26i.html)。
