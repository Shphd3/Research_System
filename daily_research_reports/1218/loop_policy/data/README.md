# 图表数字与分母

[离线报告](../index.html) · [跑前约定、复核与原始文件](../../../../research/small-model-moe/main/explore/1218_loop_policy/log.md) · [权重清单及复核出处](../../../../research/small-model-moe/main/explore/1218_loop_policy/assets.md)

每份 CSV 使用 nat/真实下一词。图中的 ΔNLL × 1000 是表中均值与区间乘一千。正值表示左项比右项损失高。stage 是优化步数。A 与 B 是两批不同样本，AB 是其合并。P1 的 A、B 与 P2 的 A、B 互斥。P3、P4 复用 P2 的同一批，C 为后加 96 行。重复测量同一输入不能增加独立文本数。

| 入口 | 定义 |
|---|---|
| [同位点表征](read_loops.csv) · [相邻几何与读量](read_geometry.csv) | 每轮首尾残差余弦。与前一轮所选专家交集除以 4。K 去 RoPE 后、V 融合后按头求邻位余弦。只算同文档邻位。读取份额是 L9 联合注意力对各槽质量的均值，不含原词旁路。 |
| [P1 改读数](read_effects.csv) · [路由](read_routes.csv) | 仅改 L9 读，AB 各 96 行每行 127 个位置。early 为 L1、2，late 为 L5、6。Kpost 直接平均旋转后 K。Vlock 固定原集合和权重。Vnear、Vfar 在每四位内按余弦选一对。 |
| [P2 改门](gate_effects.csv) · [路由](gate_routes.csv) · [逐头来源](gate_sources.csv) | L6 一次更改每个位置的同位门。32 行校准，AB 共 192 × 511 个监督位置。行对重采样。gate TV 取全部输入、全部头上相对原门的总变差均值。 |
| [两种子门复核](gate_seed_comparison.csv) | 3000 步，AB 各 98,112 目标。mean_V0…6 指每个实验对应的原生门。按 96 对行重采样 3000 次，种子 1218，每个对比复用相同抽样。与 P2 顺次推进随机数的区间有抽样误差。 |
| [P3 种子 0](cross_seed0.csv) · [P4 种子 1](cross_seed1.csv) | 每种子在相同 AB 及 C 全部 147,168 个目标上逐行重采样。locked 把门固定为逐头均值并锁回原生 L6–9 路由，donor 仅重放静态门产生的路由。mass 是分组总概率的负对数，within 是组内条件损失。 |
| [原句与路由](examples.csv) | seed0 3000 步。query 从 0 起，目标为下一位。四个例子事后选取。路由列是该查询在 L6 至 L9 的四组编号，锁定实验恢复对应权重。前缀只展示最后片段。 |
| [睿钧实验复核](kv18_recomputed.csv) | 后段重压减前段重压。先在每一篇上平均两任务和种子，再按 256 篇重采样，区别于新 K1 实验。 |

训练频率质量前 50% 为 common，末 1% 为 rare。common_known 只剔除未知词监督，概率质量仍含完整首桶。rare_first、rare_repeat 按同一打包行中同文档可见前缀判定。rare_distant 最近一次相同词元与目标相距至少 64 位。不能由此证明需要长距离证据。cal32、seen、unseen 表示当前输入词元在 32 行校准数据中出现至少 32 次、出现、零次。分组会相互交叠。
