# Conversation Memory: 方法构建与验证-真实任务中的长尾学习与抗遗忘

Conversation name: 1213-方法构建与验证-真实任务中的长尾学习与抗遗忘
Conversation ID: `01a2700c-00d2-7ca0-be2c-3f34f6354f14`
Processed by: Codex (harness: Codex desktop; model: gpt-6.3-astra)
Created at: 2026-12-13T15:46:31Z
Latest update at: 2026-12-14T00:55:29Z
Continues from: [1213-真实大模型中的注意力拆分与长尾学习](../1213-真实大模型中的注意力拆分与长尾学习/memory.md)
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `meeting=/root/.codex/attachments/c018bee0-3aa6-446e-a728-7ac405f3e869`

## 2026-12-13T15:46:31Z -- 从已有系统的具体错误筛选课题

- Summary: 用户希望独立选择有实际价值的研究问题，暂不围绕导师交付。先检查现有有效方案在哪些真实条件下仍会出错，再用共享、长尾、迁移和干扰解释。拆分是备选干预，研究者尚未裁定课题。
- Current work: 已读[会前对接](/root/.codex/attachments/c018bee0-3aa6-446e-a728-7ac405f3e869/1213-会前对接.md)，重点为 22:16–26:44、28:11 和 30:28。初查同名实体和软件版本问答、相似事实更新与缓存压缩。E01 原题各自只含一条匹配的 Darkness。新配对只作举例，未启动模型或训练。页面访问量仅代理热度。区分以证据作答、写入后保留、压缩后的额外损伤。
- Next action: AI 提案。先查真实问答中的适用条件，保留条件明确的成对问题。比较直接按条件过滤、单独给正确材料、混入等长无关材料、混入另一条件下正确的材料，交换顺序。若过滤已解决，停止架构假设。若仍系统性答串，考虑同预算比较易混样本成对学习和普通混训，测两题同时答对及后续训练的保留。新意和实际错误率待核。
- References: [项目索引](../../../../PROJECTS.md) · [问题 08](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [原始探索日志](../../../../research/small-model-moe/main/explore/1210_common_tail_attention_overlap/log.md) · [例子及原文索引](../../../../daily_research_reports/1213/README_cn.md#两部同名作品的作者) · [LongTailQA](https://aclanthology.org/2026.lrec-1.405/) · [强干扰文档训练](https://aclanthology.org/2025.acl-long.892/) · [LibEvoBench](https://arxiv.org/abs/2606.25402) · [更新干扰与回放](https://arxiv.org/abs/2609.08067)。

## 2026-12-14T00:55:29Z -- 明确本对话负责真实任务中的方法构建与验证

- Summary: 研究者将本对话从「1213-真实任务中的长尾学习与注意力拆分」改为「1213-方法构建与验证-真实任务中的长尾学习与抗遗忘」。原[机理分析对话](../1213-真实大模型中的注意力拆分与长尾学习/memory.md)继续负责理论推导和机制解释。这里从真实错误出发，提出方法、实现对照，核实实际收益和代价。
- Current work: 已调研长尾学习、遗忘与相似知识干扰。待选问题是学习相似新事实后，怎样保护低频旧事实，同时学好新知识。已备《Darkness》同名与不同名对照。论文数据未独立复现，尚未训练或选定方法。
- Next action: 组会后结合研究者反馈选题。AI 建议先用明确年份的真实问答，比较同一作者的同名与不同名作品导致的答串率。若有额外干扰，再对比多种表述、成对学习与普通混训，按相同训练预算核对新题表现及新旧同时答对率。参数拆分仍是候选。
- References: [项目索引](../../../../PROJECTS.md) · [原分析日志](../../../../research/small-model-moe/main/explore/1210_common_tail_attention_overlap/log.md) · [论文图表与对照设计](../../../../daily_research_reports/1214/README_cn.md#学完新事实旧题还答得对吗) · [同名对照图](../../../../daily_research_reports/1214/long-tail-evidence/byron-control.svg)
