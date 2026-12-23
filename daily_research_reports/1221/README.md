# 12 月 21 日研究交付

- [已有上一轮，深层还要留下什么？](loop_policy/index.html)　[引导对照 PNG](loop_policy/guidance.png) · [SVG](loop_policy/guidance.svg) · [同预算对照 PNG](loop_policy/budget.png) · [SVG](loop_policy/budget.svg) · [研究记录](../../research/small-model-moe/main/explore/1221_link/result.md)
- [多算一轮，模型多会了什么？ · 机制与文献图解](loop_features/index.html)　[组合示意 PNG](loop_features/composition.png) · [SVG](loop_features/composition.svg) · [读取示意 PNG](loop_features/retrieval.png) · [SVG](loop_features/retrieval.svg) · [已有数据](../../research/small-model-moe/main/explore/1221_link/result.md)
- [Q 变了，这一轮就读到了不同内容吗？ · 交互算例](loop_reading/index.html) · [读出示意 PNG](loop_reading/read.png) · [SVG](loop_reading/read.svg)

- [预测下一个词，值得再读一次吗？ · 三个实测例子与半数重读决策](read_gate/index.html)　[决策图](read_gate/policy.png) · [决策 SVG](read_gate/policy.svg) · [位置干预图](read_gate/location.png) · [位置 SVG](read_gate/location.svg) · [实验记录](../../research/small-model-moe/main/explore/1221_when/log.md)
- [同一份 KV 再算一轮，哪些区别更容易读出？](semantic/index.html)　[PNG](semantic/readout.png) · [SVG](semantic/readout.svg) · [实验记录](../../research/small-model-moe/main/explore/1221_semantic/log.md)
- [同题八选一与路径核对](semantic/paths.html)　[PNG](semantic/paths.png) · [SVG](semantic/paths.svg) · [数据](../../research/small-model-moe/main/explore/1221_semantic/recount.csv)
- [循环计算与语义表征研究路线审阅稿](semantic/roadmap.md)

- [L8 如何使用早层状态 · H15 组会单页](tokmix/index.html)　[15259 步 PNG](tokmix/mechanism_15259.png) · [SVG](tokmix/mechanism_15259.svg) · [6000 步 PNG](tokmix/mechanism_6000.png) · [SVG](tokmix/mechanism_6000.svg) · [Anchor](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H15_tokmix/anchor_cn.md)

- [同一份 KV 再读一轮，模型多分清了什么？ · 离线交互报告](loopstudy/index.html) · [一分钟组会稿](meeting_report/loop_readout.md) · [实验记录](../../research/small-model-moe/main/explore/1221_loopstudy/log.md) · [复核入口](../../research/small-model-moe/main/explore/1221_loopstudy/reproduce.md)
  - 机制图　[两路计算 PNG](loopstudy/flow.png) · [SVG](loopstudy/flow.svg)　[删层与复用 PNG](loopstudy/modules.png) · [SVG](loopstudy/modules.svg)　[Q7 与 Q8 的配对提问 PNG](loopstudy/query.png) · [SVG](loopstudy/query.svg)　[旧读和增量 PNG](loopstudy/carry.png) · [SVG](loopstudy/carry.svg)
  - 判断与反证　[职业选择性 PNG](loopstudy/role.png) · [SVG](loopstudy/role.svg)　[写回等幅 PNG](loopstudy/scale.png) · [SVG](loopstudy/scale.svg)　[同预算 PNG](loopstudy/budget.png) · [SVG](loopstudy/budget.svg)

- V7 d384 长训对照（北京时间 10:30）　[Loss 曲线 PNG](v7_loss/v7_loss.png) · [SVG](v7_loss/v7_loss.svg) · [逐点评估 CSV](v7_loss/loss.csv) · [日志来源与截取范围](v7_loss/sources.json) · [制图脚本](../../Projects/small-model-moe/code/1221_v7_loss/curves.py)
  - 共同验证点为第 18,500 步，共 2,422,464,000 个有效训练目标。训练曲线取每 500 步均值，每次验证覆盖同一批 1,047,552 个目标。累计更新用时不含加载、验证和存盘。

- [1221 深层共同信息与跨层对应 · 离线组会投屏](topic_position/index.html) · [四栏组会稿和一分钟口述](topic_position/meeting.md) · [测前约定及复核](../../research/small-model-moe/main/explore/1221_topic_position/log.md) · [绘图源码](../../Projects/small-model-moe/code/1221_topic_position/figures.py)
  - 相邻词位共同性　[原始能量包](topic_position/local_data.zip) · [PNG](topic_position/local.png) · [SVG](topic_position/local.svg)
  - 跨层对应　[逐目标数据包](topic_position/align_data.zip) · [PNG](topic_position/align.png) · [SVG](topic_position/align.svg)
  - 主题 × 来源位置　[原题、每题分数和代码](topic_position/topic_data.zip) · [PNG](topic_position/topic.png) · [SVG](topic_position/topic.svg)

- [L7 的共享输出如何参与 L8 选专家？ · E168L 交互图解](loop_router/index.html)　[架构 PNG](loop_router/gate.png) · [可编辑 SVG](loop_router/gate.svg) · [实验记录](../../research/small-model-moe/main/explore/1221_loop_gate/log.md#e168l-done)

- 小模型训练第 13 次组会 · [内部 AI 讨论包 ZIP](1221_Loop_KV_chat.zip) · [可单独发送的讨论稿](meeting_chat/01_discussion.md) · [离线图文](meeting_chat/01_read.html) · [资料索引](meeting_chat/00_START.md)
  - 12 月 21 日三份原稿、12 月 17–21 日会前与上次组会材料、KV 对应与位置共享、重读、专家门及 V7 长训对照。会后 15:07 快照含[曲线 PNG](meeting_chat/figures/v7_loss.png) · [SVG](meeting_chat/figures/v7_loss.svg) · [逐点数据](meeting_chat/results/v7_loss.csv)。未改动上午快照。

- 12 月 13–21 日长尾学习与 Loop KV · [研究选择讨论包 ZIP](1213-1221_MoE_Router_KV.zip) · [可单发给聊天 Agent 的讨论稿](1213-1221_discussion.md)
  - V5、合成任务、A13p、SAE、E48、同质量核账与 E165 撤回，附 KV 对应、重读、E170R 首个 100 步、E170D 冻结干预和 E171 测前方案。解压后打开 00_START.html。

- V7 逐轮专家联合训练 · [模型自行抽样和真实答案](loop_joint/drift.svg)（[PNG](loop_joint/drift.png)） · [跨篇收益归因](loop_joint/switches.svg)（[PNG](loop_joint/switches.png)） · [同答案跨文档学习](loop_joint/uptake.png) / [SVG](loop_joint/uptake.svg) · [共享矩阵的更新冲突](loop_joint/dw185.png) / [SVG](loop_joint/dw185.svg) · [输入分量门](loop_joint/role187.png) / [SVG](loop_joint/role187.svg) · [阶段报告](loop_joint/index.html) · [专家写入分解](loop_joint/protection.png) / [SVG](loop_joint/protection.svg) · [配对差值](loop_joint/paired.png) / [SVG](loop_joint/paired.svg) · [训练过程](loop_joint/trajectories.png) / [SVG](loop_joint/trajectories.svg) · [曲线 CSV](loop_joint/curves.csv) · [跨轮分发与补词的实测干预](loop_joint/home.png) · [矢量图](loop_joint/home.svg) · [均衡偏置与前缀选择](loop_joint/bias_path.png) · [实测 SVG](loop_joint/bias_path.svg) · [共享分支减半的实测影响](loop_joint/shared_effect.png) · [干预图 SVG](loop_joint/shared_effect.svg) · [选择与加工的增量视图](loop_joint/joint_view.png) · [架构图 SVG](loop_joint/joint_view.svg) · [训练记录与核验](../../research/small-model-moe/main/explore/1221_loop_train/log.md) · [专家替换梯度](loop_joint/credit.png) / [SVG](loop_joint/credit.svg) · [分发不同来源](loop_joint/source.png) / [SVG](loop_joint/source.svg)

- V7 初始值读出复用方案，L7 到 L9 的局部对照示意 [PNG](v7_readout_l9.png) · [SVG](v7_readout_l9.svg)

- V7 十轮架构与初始值读出复用方案对照 [总图与局部放大](v7_overall.html) · [PNG](v7_overall.png) · [SVG](v7_overall.svg)

- V7 同步数训练与验证 [局部对照](v7_router_check/trainval.png) · [全程验证](v7_router_check/long.png) · [原始点](v7_router_check/long.csv) · E172 [路由对照](v7_router_check/router.png) · [五轮数据](v7_router_check/router.csv) · [独立图 SVG](v7_router_check/router.svg) · [训练图 SVG](v7_router_check/trainval.svg) · [验证图 SVG](v7_router_check/long.svg) · [从零训练记录](../../research/small-model-moe/main/explore/1221_readout/log.md)

- [Loop 共用一份 KV，哪些细节还得逐词保留？ · 五部分离线讨论稿](kv_reads/index.html)　[两轮读取算例 PNG](kv_reads/reads.png) · [SVG](kv_reads/reads.svg) · [既有实验表](meeting_chat/results/locality.csv) · [V6 按写点干预](meeting_chat/results/v6_policy.csv) · [V7 重读干预](meeting_chat/results/confirm_effects.csv)
  - 复核跨层均值的额外收益。读出误差分解为条件推导，三种读取方式为交互教学算例，尚无新增模型测量。
