# Conversation Memory: 1127-Attention 混叠与叶专家梯度冲突

Conversation name: 1127-Attention 混叠与叶专家梯度冲突
Conversation ID: 01a21bb3-44af-7a80-a704-19912a792840
Processed by: Codex (harness: Codex; model: gpt-6.2-sol)
Created at: 2026-11-27T06:36:15Z
Latest update at: 2026-11-27T06:44:55Z
Continues from: [1126 SAE 特征聚类与表征分析](../1126-sae-特征聚类与表征分析/memory.md)
Environment: repo=/data/250010109/Research_System; exec=/data/250010109/MoE_Router

## 2026-11-27T06:36:15Z — 启动冻结存档诊断

- Summary: 在统一长尾学习问题下，检验整 token 路由时混合的信号有多少来自 Attention 的高频子空间，以及这个分量是否加剧末层专家的稀有与其余词梯度抵消。
- Current work: 用户授权 A0 和历史 HD4-T 第 2000 步的只读回放。在同一冻结验证面板上拟合与测试分离，使用随机同秩和等能量对照。HD4-T 深层路径由冻结教师给出，学生 Attention 干预下固定回放。
- Next action: 复用原 32 条序列、词频档和专家梯度口径，检查 Attention 前向重放与原梯度基线，再运行反事实。
- References: [已有梯度测量](/data/250010109/MoE_Router/experiments/1127_opt_dynamics_diag/report.md)；[研究记录](../../../../research/from-attention-to-search/main/explore/1127_attention_aliasing/log.md)；[执行目录](/data/250010109/MoE_Router/experiments/1127_attn_aliasing_diag)。

## 2026-11-27T06:44:55Z — 冻结诊断实测完成

- Summary: A0 与 HD4-T 第 2000 步的末层均观察到低频查询在输出方向上重叠。秩 16 干预相对等能量随机使梯度余弦向零移动 +0.0451 和 +0.0287，分别对应 A0 平坦专家与 HD4-T 叶专家。两套模型的留出 NLL 分别升高 0.0417 和 0.0334 nat/token。
- Current work: 四项读数与三张图齐全。用户仍需判断是否优先研究输入写入或预测误差，两条路径在本次干预中同时改变。
- Next action: 若继续机制诊断，固定教师路由与原模型的输出梯度，只替换末层专家的输入，再与等能量对照配对。这能判断减弱冲突是否来自专家收到的输入。
- References: [研究记录](../../../../research/from-attention-to-search/main/explore/1127_attention_aliasing/log.md)；[完整诊断](/data/250010109/MoE_Router/experiments/1127_attn_aliasing_diag/report.md)；[逐图核验](/data/250010109/MoE_Router/experiments/1127_attn_aliasing_diag/numeric_check.md)。
