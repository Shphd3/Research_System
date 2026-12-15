# Conversation Memory

Conversation name: 1203-小模型训练-4-Rank-One 分离优化与合成验证
Processed by: Codex (harness: Codex desktop; model: unknown)
Created at: 2026-12-03T03:07:15Z
Latest update at: 2026-12-03T03:55:25Z
Continues from: [1202 主推导](chatgpt-conversation://6b0fe55f-75e0-83ea-b128-d21afb4ea652) 与[分支](chatgpt-conversation://6b1004a6-8f30-83e9-bd0b-e7365290c9dd)
Environment: repo=/data/250010109/Research_System, exec=/data/250010109/MoE_Router
Source conversation ID: 01a239da-ef42-7ad2-b6bf-ad372c83e7ab

## 2026-12-03T03:07:15Z -- 创建

- Summary: 本对话承接两个 1202 推导，研究者要求从原 rank-one 算法出发设计优化算法、画架构并检验三种效率。
- Current work: 已记录本地合成实验的预测、容量口径与归因对照。
- Next action: 用成对样本流验证达标样本、算术成本和实测时间。
- References: [项目索引](../../../../PROJECTS.md) · [Anchor](../../../../research/small-model-moe/main/problem_anchors/01_conditional_capacity/anchor_cn.md) · [实验日志](../../../../research/small-model-moe/main/explore/1203_rankone_separation/log.md) · [继承日志](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md)。

## 2026-12-03T03:18:56Z -- 研究者新增的目标和待验证假说

- Summary: 研究者希望用有组织的专家数取代扩大全局 hidden dimension，达到宽模型的长尾学习质量。重点移至 attention 编码时拆分，再由内部或外部解码通路分化读取。研究者认为特征存在语义对应，并提出加快共有通路学习、保留长尾信息的设想。
- Current work: 已登记真实语料 E06；分别检验特征关联、前置与后置分化、更多专家与更大宽度、共有通路优化、跨层共享 K/V。各命题的实测边界以各自记录为准。
- Next action: 依照 E06 完成单节点四卡 H100 Reserved 的成对训练，逐条件报告三个效率指标。
- References: [Attention Anchor](../../../../research/small-model-moe/main/problem_anchors/03_spectral_attention_training/anchor_cn.md) · [E06 方案](../../../../research/small-model-moe/main/experiments/03_spectral_attention_training/E06_encoder_split/protocol.md) · [E06 日志](../../../../research/small-model-moe/main/explore/1203_attention_encoder_split/log.md)。

## 2026-12-03T03:55:25Z -- 理论、合成与真实语言模型交付

- 合成联合任务允许理想簇号，从混合输入估计方向，含校准的 1,792 样本对 Adam 的 3,968。匹配预条件的稠密模型能重复分支预测。容量上十个千维专家覆盖万维的充分条件包括互斥子空间、可选的局部输出接口。
- DCLM 共 59 条从零拟合与 6 条续训。39 条正式拟合分在四张独立 H100 Reserved，均已结束释放。窄前置四专家对宽稠密中期双门槛的数据、估计算术、实测更新效率分别约 0.80、1.22、0.71；宽终点 0/3。另训四倍数据后各窄臂都是 1/2 达到宽终点。独立分片上，普通 pre 相对 post 两次平均尾部均更差，共享 K/V 相对自身 pre 基线两次平均尾部均更好。全局与稀有知识质量仍须独立衡量。
- 24 个真实终点的独立干预均支持共享 Q/O 的头频更新与尾频有局部冲突。针对同批梯度的局部单边投影已真实续训，三对都推迟达标，且终点三对总体 NLL 均变差。功能分组、源端 rank-one、路由词义关联、尾部知识反事实都已有对照。工作基线建议使用共享 K/V 的窄稠密，并保留等预算后置专家和宽稠密；研究者尚未裁定正式方向。
- 原始材料入口仍为两个 1202 对话与本轮全部附件。此次结果与方法的权威入口是 [真实训练报告](../../../../research/small-model-moe/main/experiments/03_spectral_attention_training/E06_encoder_split/summary_cn.md)、[详细实验记录](../../../../research/small-model-moe/main/experiments/03_spectral_attention_training/E06_encoder_split/detailed_cn.md)、[实验日志](../../../../research/small-model-moe/main/explore/1203_attention_encoder_split/log.md)及[合成实验报告](../../../../research/small-model-moe/main/explore/1203_rankone_separation/report_cn.md)。
