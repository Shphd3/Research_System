# Loop Transformer 的语境读取、长尾更新与预测机制

[原阶段报告](anchor_cn_final_report.md) · [H05 后续复核与训练终点](H05_context_router/anchor_cn.md#跨实验复核) · [实验日志](../../explore/1211_loop_mechanisms/log.md) · [恒杰 V3 报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf)

我们希望小模型先用语境找到有用的历史，再用细节把低频事实或组合预测对。这个目标涉及历史表示、何时读哪个档案、共享参数里的更新，以及何时停止循环。我们检验这些解释，再据此判断是否有理由调整 KV 或 MoE 路由。

本轮把尚老师的会议问题与恒杰 V3 的实证衔接。自然材料由可加载的已训练 Loop 冻结重放。参数训练限于机制可控的合成题。既有 E01/E02 和 09 的证据保留原口径。

| 编号 | 问题 | 科学问题 | 实验 |
| --- | --- | --- | --- |
| H01 | 循环是否先积累语境，再按任务需要写回局部信息 | [Anchor](H01_coarsening/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E01_coarsening/protocol.md) |
| H02 | 冻结后段读取需要新 Key、细节 Value，还是两者都需要 | [Anchor](H02_kv_factorial/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E02_kv_factorial/protocol.md) |
| H03 | 早轮 Query 能否读出历史词的后轮 Key 和 Value | [Anchor](H03_past_kv_alignment/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E03_past_kv_alignment/protocol.md) |
| H04 | 为什么跨槽共用分母与先分槽再平均会给出不同结果 | [Anchor](H04_slot_softmax/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E04_slot_softmax/protocol.md) |
| H05 | 什么时候应把上轮检索结果单独给路由器 | [Anchor](H05_context_router/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E05_context_router/protocol.md) |
| H06 | 公共 Key 方向会压过尾事实，还是帮助定位尾事实 | [Anchor](H06_common_score/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E06_common_score/protocol.md) |
| H07 | 共享方向的重叠和后续公共更新何时拖慢长尾学习 | [Anchor](H07_update_overlap/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E07_update_overlap/protocol.md) |
| H08 | 多步预测的优势来自额外监督、连续状态，还是前一词泄漏 | [Anchor](H08_latent_mtp/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E08_latent_mtp/protocol.md) |
| H09 | 连续两轮状态变化小能否作为逐词早停信号 | [Anchor](H09_early_exit/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E09_early_exit/protocol.md) |
| H10 | 分组局部监督能否替代来自后轮的梯度 | [Anchor](H10_gradient_through/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E10_gradient_through/protocol.md) |
| H11 | 池化后归一化和语义门能否各自解决 V3 的读出问题 | [Anchor](H11_norm_gate/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E11_norm_gate/protocol.md) |
| H12 | 后轮对独立 Query 与输出投影的依赖 | [Anchor](H12_read_qo/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E12_read_qo/protocol.md) |
| H13 | 浅层位置对应与深层 KV 共享 | [Anchor](H13_kv_grain/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E13_kv_grain/protocol.md) |
| H14 | 固定 KV 后的关系组合与循环依赖 | [Anchor](H14_relation_loop/anchor_cn.md) | [Protocol](../../experiments/10_loop_mechanisms/E14_relation_loop/protocol.md) |
| H15 | L8 的查询是否需要直接取用早层状态 | [Anchor](H15_tokmix/anchor_cn.md) | [冻结干预记录](../../explore/1221_tokmix/log.md) |
| H16 | 共享一份深层 KV 后，下一轮还能多用到什么证据 | [Anchor](H16_loop_evidence/anchor_cn.md) | [冻结干预记录](../../explore/1222_loop_evidence/log.md) |
| H17 | 选事实是否指导后轮选词 | [Anchor](H17_b8w9/anchor_cn.md) | [四格干预](../../explore/1222_b8w9/log.md) |
| H18 | 写入次数不变，末次 KV 从 L7 提前到 L6 值得吗 | [Anchor](H18_write_timing/anchor_cn.md) | [前移与输入适配实测](../../explore/1222_write_timing/log.md) |
| H19 | 同阶段及跨阶段能否延长复用 | [Anchor](H19_stage_write/anchor_cn.md) | [覆盖写入与功能证据](../../explore/1222_stage_write/log.md) |
| H20 | K 的跨层重合能否预测两轮共同使用的检索方向 | [Anchor](H20_k_overlap/anchor_cn.md) | [E20 方案](../../experiments/10_loop_mechanisms/E20_k_overlap/protocol.md) |
