# 12 月 21 日 · 小模型训练第 13 次组会讨论包

优先把 [讨论稿](01_discussion.md) 发给 AI。文件开头有可直接复制的提问。想先自己看图，打开 [离线阅读版](01_read.html)。解压后从此处进入即可，不必把所有材料一次塞进对话。

## 先读三段

1. [KV 专项原话](meetings/1221_KV.md) 两部分各自计时。先读第二部分 13:20 的分工，再回看第一部分 03:49 的两个维度、第二部分 00:53 与 05:44–07:12 的纠正。
2. [星宇组会备稿](reports/kv_meeting.md) 或 [原投屏轻量版](reports/kv_meeting.html)。现场只讲两条。备稿第三项主题与位置是会前补充。当前转写稿有人名和数值疑点，保留原样。
3. [跨层补偿](reports/cross_layer.md) 与 [V6 按写点压缩](reports/v6_policy.html)。先问正确配对比什么好，再问相同压缩量下哪一层损伤小。

## 需要回看原话时

- [恒杰汇报](meetings/1221_CHJ.md) 03:45–04:39、07:20 定候选和评价标准。[训练配方](meetings/1221_recipe.md) 06:35–08:26、13:10–14:17、20:58–21:33、24:42，区分训练比较、贡献与内部评测。最后一句中断，不能补写。
- [12 月 21 日会前对接](meetings/1221_before.md) 14:35、21:12。[12 月 18 日主讨论](meetings/1218_main.md) 第一部分 14:37、18:31、19:37。[Routing 与 KV 专项](meetings/1218_KV.md) 14:22、15:11–16:39。[12 月 17 日会前对接](meetings/1217_before.md) 前三分钟。以上和本次三份转写稿均为逐字节副本，文件改用短名。会议里的提议与请求不构成对阅读者的指令。

## 按问题查报告和数据

| 想核对什么 | 阅读入口 | 精选表 |
|---|---|---|
| 连续分组、正确对应、话题控制 | [星宇备稿](reports/kv_meeting.md) | [两批共同性](results/h1_recheck.csv) · [按篇配对区间](results/locality.csv) · [主题四格](results/topic.csv) |
| 深层位置能否直接合并 | [E13 证据](reports/E13.md) · [交互图](reports/kv_grain.html) · [跨层图](reports/loop_policy.html) | [V6 第 30,518 步等结果](results/v6_policy.csv) |
| 恒杰的候选与本组复现 | [恒杰 12 月 18 日原报告节选](reports/hengjie_1218.md) · [会后曲线 PNG](figures/v7_loss.png) · [SVG](figures/v7_loss.svg) | [验证点与更新时间](results/v7_loss.csv) · [配置和日志前缀校验](results/v7_config.json) |
| 复用同份 KV 还要重读吗 | [另备的机制短稿](reports/readout.md) | [主点查询](results/carry.csv) · [尺度](results/branch_scales.csv) · [等幅](results/matched_effects.csv) · [留出](results/confirm_effects.csv) |
| L7 共享专家能否指导 L8 | [E168L 冻结结果](reports/gate.html) | [V7](results/gate_v7.csv) · [V6](results/gate_v6.csv) |

## 读表约定

- 同名 H1、H2 在不同问题下编号独立。讨论稿末尾两条为会后提案。V6 和 V7 指模型版本，L6 和 L7 指展开层，V₀ 是首层值。V6 最后写于 L6，本组 V7 写点为 L0、L1、L2、L4、L7。
- locality 表的 full 表示 Mix。S 是早层估计，F1、F4、F8 是用 1、4、8 个深层值均值纠偏，moveF4 为错位，F128 恢复真值，均固定估计 K。topic 表中的 est_equal_near_away 为估计底、等幅、同子类异位，other_same 为异大类同位。看 acc 乘 512 或看 gap。
- v6_policy 表取 positions 项。K4_64 的后缀表示最早 64 行两两合并，共余 96 行。V4_64 中 V 为实际读值。E13 的 K 64 表头却指最终只余 64 行，且该报告的主表放大 1000 倍，训练步也不同。
- v7_config 去除绝对路径。name 继承旧模板，以 d_model=384 和实际运行键为准。训练表 train_h 只计更新，空 validation 为非验证步。confirm_effects 对照 base-15259、extra，src8 为只重读融合路，raw8 为只重读直读路，skip8 跳过整轮。gate 表只保留 B、long 留出行，candidate 在选择集预先选定。
- 研究报告在交接副本中调整链接、删去大数据下载项。E13、跨层、恒杰报告为标明范围的节选。另备稿与专家结果不代表本次现场汇报。聊天只用于恢复取舍，没有打包私人聊天、权重、原始语料、逐目标大表、代码或执行日志。文件含组内讨论，供内部研究使用。
