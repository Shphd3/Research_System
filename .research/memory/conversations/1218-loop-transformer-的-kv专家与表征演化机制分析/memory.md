# Conversation Memory: 1218 Loop Transformer

Conversation name: 1218-Loop Transformer 的 KV、专家与表征演化机制分析
Processed by: Codex (harness: Codex; model: gpt-6.3-astra)
Created at: 2026-12-18T12:01:53Z
Latest update at: 2026-12-18T13:07:30Z
Continues from: none
Environment: repo=/data/250010109/Research_System exec=/data/250010109/MoE_Router attachments=/root/.codex/attachments

## 2026-12-18T12:01:53Z -- 独立开题

- Summary: 星宇和睿钧协作分析恒杰固定配方。星宇同样做 KV。先研究已有写入、融合与复用产生了什么性质，再问有无按语义合并的依据，以及如何影响专家与预测。每次对话保留一句最重要的回忆提示。
- Current work: 已通读两份勘误稿。检查原模型权重与重建模型。名称依研究者标题，线程 01a288ff-da28-7651-aefe-c3ce4a9df39f。当前仅授权只读检查、分析代码和冻结实验。不可恢复训练、新增大训练或提交远程资源。
- Next action: 先按代码辨明合并的轴与强制共享，再按问题记录的对照执行。没有同版本权重时单列缺口。
- References: repo/PROJECTS.md 管归属。attachments/bef0329a-245a-4d6c-8a99-bdf32c2b1209/已粘贴的文本.txt 是研究范围。attachments/a998243d-ab22-43bf-a75f-08e9445b59b1/ 是两份原稿。repo/research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md 管地址与内容的可替代性。

## 2026-12-18T12:35:22Z -- 冻结分析首轮与查权重范围

- Summary: 星宇与睿钧协作，星宇本人也分析 KV。每次优先提醒“何时写、同位置混哪些历史、是否真的减少位置”是三个问题。先查恒杰已有固定配方能做什么。不要把输入门的效用称为语义压缩。
- Current work: 两份原稿、协作仓、恒杰实际实现和睿钧反例已核对。inspire-ppu 经已运行的 small-0 查过团队盘，连接重试已恢复。V6 报告为 RTX PRO 5000 两节点，V7 B 只输出 JSON。没有找到原版可加载权重。K1 A0 两个种子冻结探索已记录，属于不同实现。尚不能裁定 V7 的功能和可扩展策略。首次空重放及后缀检查的修复见日志。编码继续用 collaborative-coding 和指定 GPT-6.2 Sol，复用 01a28905-4b61-7370-9194-8490ee1a61bd。
- Next action: 若有新路径，先核 V6 的 D3_v6_d640_iso440m.pt 与配套数据。优先复查 L6 五源门和路由四格。没有同版证据，就单列 K1。当前会话限只读检查、分析代码和冻结分析。无新增训练、恢复旧任务、提交远程资源或外发授权。
- References: repo/PROJECTS.md 管归属。repo/research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md 增加独立探索入口，既有裁定不变。repo/research/small-model-moe/main/explore/1218_loop_policy/log.md 管假设、失败与结果，同级 assets.md 管出处，decisions.md 管待决变量。repo/Projects/small-model-moe/code/1218_loop_policy/ 为分析程序。exec/experiments/1218_loop_policy/ 为原始证据。repo/daily_research_reports/1218/loop_policy/index.html 为离线阅读入口。

## 2026-12-18T13:07:30Z -- 周一讨论选题与一次对照

- Summary: 已用 Codex 应用重命名，回读标题与本记录一致。星宇要先定周一 12 月 21 日的组会问题，再共同讨论恰好一个下一步。先读原论文收窄直觉。这轮只讨论，未运行新实验。
- Current work: AI 选题草案是同一个词在不同上文中是否需要保留不同轮次的 V。K1 门查表改变整行所有位置，查表对象是比例。不能把与原生的差额解释成语义份额。首选已有 K1 A0 两种子，V6/V7 原版权重仍未核到。P1–P4 的原始结果与相应边界依旧由日志负责。讨论重点与正式实验决定分开。
- Next action: 仅讨论一项尚未批准或执行的区分性对照。固定原句各词位和原始 K/V，只移植一个前文位置的 L6 来源门。比较改变相关上文与无关上文所得的门，测后续目标词相对竞争词的优势。第 1609 行 once 和 but 可帮助讲清写和读的顺序。若用户改变选题，跟随其裁定。不可把此提议当作开跑授权。
- References: repo/PROJECTS.md 管归属。repo/research/small-model-moe/main/explore/1218_loop_policy/log.md 管 P2–P4，assets.md 管资产与查找边界。repo/daily_research_reports/1218/loop_policy/data/gate_effects.csv 的 unseen 和 examples.csv 可复核全前缀影响。repo/Projects/small-model-moe/code/1218_loop_policy/gate.py 管实际操作。相关原文为 arXiv 2606.02780 表 1、2606.05014 第 3.2 节与 Identity on Demand 第 4 页。
