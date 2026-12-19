# Conversation Memory: 长尾学习的理论与机制

Conversation name: 1217-长尾学习的理论与机制｜共享计算、专家拆分与门控
Processed by: Codex (harness: Codex; model: gpt-6.3-astra)
Created at: 2026-12-17T05:39:53Z
Latest update at: 2026-12-17T07:03:52Z
Continues from: 上轮未定位到同 ID 的项目 memory.md，指定会话为 /root/.codex/sessions/2026/12/08/rollout-2026-12-08T13-28-08-01a255d7-146a-7ef2-b19f-5daa4990fbf6.jsonl
Environment: repo=/data/250010109/Research_System exec=/data/250010109/MoE_Router attachments=/root/.codex/attachments sessions=/root/.codex/sessions

## 2026-12-17T05:39:53Z -- 建立长期研读入口，等待本轮会议材料

- Summary: 星宇要从长尾习得、保持和计算成本判断何时增设专家、如何门控，以及 U-Net 如何利用粗条件和细节。当前对话 01a2827a-d8ab-7f92-9aae-a9ed42fcb773。一次带读一个问题，从例子、假设到算式和反例，复杂内容配离线交互图。讲完只留一道理解题，等回答再推进。
- Current work: small_model 已快进至 a7d62ce，原有未跟踪文件校验一致。已回查上轮需求、定位理论依赖、核算定义与双位置特例、核对部分预算和保持数据。索引含 11 次讨论的 28 份历史候选底稿。尚未收到本次新上传和结束信号。逐段通读、全部推导审核与跨会裁定待续。会后分工、录音发言和当前授权须分开。仅阅读、核算和分析已有证据。禁止新训练、提交远程作业、编辑合作者文件、提交或推送。
- Next action: 每批更新本次收件、版本差异、说话人和分段时间。等星宇说“上传完成”再交付演化图、理论与证据地图和第一讲。先辨认 Common 与 Long-tail 的对象，暂缓复杂梯度。每次回到实验先查 12.14 日志末尾及数据，保留不确定和反例。
- References: daily_research_reports/1217/dingyi-reading/index.md 连接会议底稿、丁毅正文与 world、星宇报告和各组实验。research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md 定义问题。research/small-model-moe/main/explore/1217_unet_moe/log.md 记录仍在更新的配置和证据。research/small-model-moe/main/explore/1216_causal_experts/log.md 核对 12.13 的反例与路线变化。/root/.codex/sessions/2026/12/17/rollout-2026-12-17T05-30-18-01a2827a-d8ab-7f92-9aae-a9ed42fcb773.jsonl 为本轮用户原始要求。历史 AI 解释仅用于定位。

## 2026-12-17T07:03:52Z -- 首批会议稿与主对话方向核对

- Summary: 依星宇要求改成不含人名的标题，已复查题名。沿用原会话目录。收到并通读第一批 8 份，每份均有字节一致的旧副本。主对话中星宇 12/17 11:44 优先同预算、固定长尾曝光比较平坦与嵌套门控，动态增专家暂缓。
- Current work: 回看了 01a27e01-aa37-7fb2-9715-8db9f5cfade0 和 12.14 的实测。按题复算 U15/U21、U30a/b、U30d 部分配置。当前教学问题是任务规则共享、曝光与内部特征频率的区别。82401 例题可切换 gold 和 amber。原门控已有粗信息。额外门控的作用、功能聚类与加专家条件仍待证。U34 和 N3 需查后续。当前会话未启动训练或提交任务。
- Next action: 等星宇回答概念问题或发下一批材料。收到“上传完成”后再综合跨会议证据、理论地图和第一讲。旧对话的执行授权不转入本轮。
- References: daily_research_reports/1217/dingyi-reading/index.md 逐段定位录音、代码和证据。同目录 routing.html 与 routing.csv 展示原题、对照和分母。research/small-model-moe/main/explore/1217_unet_moe/log.md 每次从末尾查最新结果。
