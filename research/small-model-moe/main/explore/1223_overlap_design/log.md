# 12 月 23 日　从 K 的跨层重合到两次读取

[H20 问题](../../problem_anchors/10_loop_mechanisms/H20_k_overlap/anchor_cn.md) · [E20 方案](../../experiments/10_loop_mechanisms/E20_k_overlap/protocol.md) · [会前逐段解读](../../../../../daily_research_reports/1223/kv_overlap/会前对接逐段解读.md)

## 设计前的判断

星宇认为语言结构、共享投影和模型学到的检索功能可能同时存在。要求先写清 Anchor 与完整 Protocol，执行另行推进。上次组会后段 03:05 对星宇工作的描述有误，不能据此把寻找保存间隔列成导师作业。12 月 23 日 02:19 和 12:46–12:53，睿钧提出可选路线。05:43 是三项研究问题，07:22 他纠正了单层统计的解读。按说话人和原段落追溯：[尚老师](../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_KV.md#L35) · [睿钧](/root/.codex/attachments/8d802519-68ff-4eec-88d5-ce9202b81268/1223-会前对接1.md#L49)。

**AI 自查。** 同样的重合率可以来自不同坐标方向。换一套投影造成的损伤混有模型适配。K1 与 K2 的同阶段几何量不能用 K4 与 K7 的跨阶段频率结果直接解释。旧数据只能启发本次设计。最强对照是使用同一套真实投影、相同归一化与位置，只给各向同性输入，让它独立预测哪些方向会被使用。用同一对真实写入检验实际任务，再问真实重合的排序是否多提供了信息。若只靠投影就能选得一样好，停止把重合作为独立的筛选信号。参数更新上的竞争另作局部检验。

## 当前状态

2026-12-23，北京时间。H20 和 E20 为 AI 方案。预期、分组和判据仅在相应文件维护。E20 全部阶段 NOT RUN。未改 H19、旧结果或已有训练。已有数据出处与不确定性见 H20 §7。后续只在此追加登记、校验、偏差、失败和结果路径，保留原预测。

## 本次文档与输入检查

仅核对文档、旧证据和文件可访问性。按 E20 §5 列出的清单以 check_assets.py --strict 检查权重、源码、词表、题源和网页。9 个输入 ID 可访问，未加载权重或生成新题。输入有效性留给 P0。方案依赖的既有文件 SHA-256 如下。

- /data/250010109/MoE_Router/experiments/1222_stage_write/m32.npz　494a3e8031a43f9ae752b702b3b8eb49288fdb98319dc7f911d1acfc07d4f65a
- /data/250010109/MoE_Router/experiments/1222_stage_write/m24.npz　f4d86b895d7c708c27690caa8c5beaf8d5eb1279e3888b1c64b1ddc1f3aaa59b
- Projects/small-model-moe/code/1222_stage_write/data19.py　915f446a9fb7c5fda74d7d4f05e13024ee2bad95a3115ea34d77caae868a4995
- Projects/small-model-moe/code/1223_write_mechanism/probe.py　e60bcd532e385b2f4555d01a455175ab852ad4675d06a00530a01b0c95dbaaf0
- Projects/small-model-moe/code/1223_k_overlap/geometry.py　5135a811fbe32c005e5b65d44fe95f68d1e3caf5a96d7d784099b1f31650d357
- Projects/small-model-moe/code/1223_k_overlap/tvcontrol.py　56be891238735a83b25a6b32acebd6a00b5dc0d522e822b14b0b401f2f8f9c2d
