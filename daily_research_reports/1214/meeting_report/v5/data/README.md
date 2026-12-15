# 表格、样本和计算口径

[组会入口](../README.md) · [推导和检验](../methods.md)

表格用 UTF-8，CSV 首行为字段名。概率、重叠率和命中率通常存为 0 到 1 的小数。损失采用自然对数。层从 0 编号。试验单元是配对抽样流。各流共用相同题面。没有全部通过时，倍率一栏留空，先看分母和通过数。步骤从 1 起算，未达标按文件用空白、0 或 −1，不能当作实际的 0 步。初始值在标明 step=0 的记录中。

## 1　旧 E01 和实际梯度

| 数据入口 | 怎样读 |
|---|---|
| [示例答案](example-choices.csv) · [分子分母](example-proj.csv) | 第 241 行问 Endpeace。全词表下一词、候选归一和完整字符串分开计算。 |
| [三阶段前八方向](a0-rank8.csv) · [各层各秩](overlap.csv) | 在 relation=all、objective=nll 下，ref=qa 是热门参照，copy 是同页复制，text 为普通续写。mean_grad 先平均，event 逐题累计。margin 用两候选分差求导。QKV 联合只取一份秩。 |
| [总量分解](mean-vs-each.csv) · [改变参考秩](a0-by-rank.csv) · [删除一对](leave-one.csv) | 37B 指 A0 已看过的训练词元。重抽区间按文档对处理，关系平均的留一范围不作置信区间。 |
| [读取分差](reading-A.csv) · [位置和 V](position-value.csv) · [数值检查](position-precision.csv) | A 是竞争位置减证据位置中由被删部分贡献的分差。局部 QK 导数和 V 输出对比单位不同。 |
| [限制两个位置](candidate-mask.csv) · [按段平均内容](value-pool.csv) | gold 给出两候选的首位置。each 由各头自选，pooled 先跨头平均分数。pool 保留权重并替换段内 V，shift 让平均区域错位。 |
| [两种目标的证据行为](fact-probes.csv) · [方向传递](per-relation-transfer.csv) · [传递汇总](rho.csv) | 关系有序，来源和目标互换会改变分母。响应可为负，也可超过 1。 |

## 2　自然流、写入和来源影响

[字面计数](word-frequency.csv)用 8192 个原始槽组成一批。repeat_any 是局部重复大写词元规则，cue_any 是四类关系提示并集。两者都是代理。另见[各分组预测](word-contrast.csv)、[模型比较](dclm-behavior.csv)和[重叠](word-overlap.csv)。

[有效批原读数](batch-projections.csv)与[梯度方差](dclm-noise.csv)改按有效预测位置打包，合计 524288 个位置。比较批量大小时固定位置集合。源之间的协方差保留。

[回放](replay.csv)、[64 步](after64.csv)和[逐关系](after64-relations.csv)有两个口径。measured_keep 是参数位移沿原写入方向的留存。keep_nll 是跳过与写入的损失差相对初始差值。后者可以超过 1。参见[平均帮助与波动代价](update-effects.csv)及[去投影、等范数对照](update-projected.csv)。

## 3　真实问答训练

qa1 是初始开发网格，qa2 是扩展网格，qa3 为同一步长和单分支复核。前两轮各有开发表、检查点、试验、配对重抽和逐格计数。第三轮复用开发选择。统一命名中的 all 指 Q、K、V 一起分开，部分表里 rel=all 另指对所有关系汇总。第三轮 shared 指固定 0.0016，unified 是开发统一步长，tuned 为分块共享，weighted 为重加权，tail_only 是全分模型的长尾路径服务所有题。

- [首轮门槛](qa1-sensitivity.csv) · [扩展门槛](qa2-sensitivity.csv) · [固定步长](qa3-sensitivity.csv)。主判据是 scale=primary、fraction=0.75、strict=0.8、w=3。每 20 步读一次。strict=0 跳过行为检查。原始零损失约束格仅作诊断。
- [同率逐流](qa3-trials.csv) · [各关系和步骤](qa3-endpoints.csv) · [关系贡献](qa3-relation-gain.csv) · [配对差](qa3-paired.csv) · [成功交叉计数](qa3-discordance.csv)。每关系 10 对文档，20 条事实，40 个原始顺序题面。每个完整事实有 6 种读法。差值为 tag 减 ref，置信范围是 4000 次配对重抽的分位数。
- [公共损伤容忍题数](qa3-public-limit.csv) · [每流最低要求](qa3-public-seeds.csv) · [普通续写](qa3-continuation.csv)。公共题 66 个，allowed=3 对应原门槛。普通续写 512 个文档各一个目标。
- [Trying 题面](trying.jsonl) · [两种顺序逐检查点](trying.csv)。每个 gap 是正确串的对数联合概率减另一串，正值算选对。改写属于实验条件。切勿当作真实作者变化。
- [行为读点](choice-by-check.csv) · [按轮汇总](choice-by-round.csv) · [逐事实](choice-by-fact.csv) · [损失分档](choice-by-band.csv)。band 为 0 至 4，分界依次是 0.1、0.3、主门槛约 0.613、1.0，左闭右开。−1 为全部。末次同率四臂的 2560 个观测只覆盖 80 条不同事实。

## 4　公式和敏感性

| 入口 | 口径 |
|---|---|
| [旧 V1](v1.csv) · [概率和误差](units.csv) · [行为下界](choice-bounds.csv) | 旧相对均方误差用百分数。V5 的 eps 为每簇超额交叉熵。p_lower 是 90 个簇、两种内容条件的统一概率下界。 |
| [恢复](retention-theory.csv) · [第 90 簇](step90.csv) · [连续近似](flow.csv) | 梯度流只预测起点，忽略抽样、跨簇和限幅。不能将 G 当作真实模型提速。 |
| [原表和复算](v5-thresholds.csv) · [每条流](v5-individual.csv) · [机制分项](v5-contrasts.csv) · [后期替换](v5-late.csv) | doc 前缀表示原表。其余是独立实现。first、start、confirm 分别是首次、合格窗口起点、确认。比值先逐对计算。 |
| [只改 κ 的 13 种设定](v5-kappa-treatments.csv) · [5824 组判据](v5-kappa-window.csv) · [各档比值](v5-kappa-contrast.csv) | 按 baseline 除以 treatment。isolate 仅置零公共重叠，M 同时改变其他假设。D_proxy 是候选分差分块系数。 |
| [确定性各簇](v5-feedback-per-cluster.csv) · [交换状态](v5-feedback-states.csv) | D_proxy 与 proxy_noV 只差 V 的公共重叠。位置侧和内容侧可取自两条轨迹。第 84 簇限制时间。 |

## 5　中文名册

[三道样题](roster-three.jsonl)分别为公共、干扰、交集。每条含 32 个候选。correct_index 从 1 起算。簇号 0 是公共，1–12 只认职业，13–24 两个条件都要符合。训练按题型概率 0.95、0.025、0.025 和职业排名倒数抽取。每条评价面板是 1024 道公共题和 24×64 道长尾题，故不能从评价样本占比反推训练频率。

[训练首批含核验码](roster-first-batch.jsonl)为固定字段流 17221 的第 1 步，256 道。0 位代表负一，1 位代表正一。[句中读法](roster-2560.jsonl)和[固定读法](roster-fixed-2560.jsonl)是两个独立测试抽样。评价时解析地积分掉核验码。

[生成器](make_roster.py)与[文本及分割](roster-bank.json)放在同一目录。使用 Python 3.10+ 和 NumPy 1.22+。在该目录执行。未传 step 时导出平衡评价题。下面的训练命令使用 NumPy 重抽核验码，文本和目标下标能核对，核验码以保存的首批为准。CUDA 模式另需 PyTorch，设备改变可能改变随机码。

~~~bash
python make_roster.py --split test --seed 17240 > fixed-replay.jsonl
python make_roster.py --split test --seed 17140 > sentence-replay.jsonl
python make_roster.py --split train --seed 17221 --step 1 --n 256 --codes numpy > fresh-batch.jsonl
~~~

[公共起点](roster-start.csv)用开发题选择。独立评价另查 [sentence](roster-sentence-scores.csv) 和 [fixed](roster-fixed-scores.csv)。[固定字段按簇](roster-fixed-by-cluster.csv) · [按任务比较](roster-fixed-pass.csv) · [换职业写法](roster-fixed-transfer.csv) · [配对步数](roster-fixed-paired.csv) · [输入重叠](words-k.csv)。

[相同剂量](roster-dose-summary.csv)和[越界时段](roster-dose-timing.csv)来自 17321–17328。[先小后大](roster-ramp-summary.csv)和[配对](roster-ramp-paired.csv)来自 17521–17528。若一边未通过，只能报告不计公共约束的长尾时间。不可补上一个比值。

## 6　中文红蓝徽章

[完整 768 道题](badge-768.jsonl)提供中文提示、语义颜色、红蓝条件概率和分组权重。公共组的标签来自冻结预测。分布按 0.8、0.1、0.1 抽样。每个长尾类型下分 4 个职业。每步 8192 次抽样，公共题保护原概率。

[几何占比](badge-overlap.csv) · [方向响应](badge-transfer.csv) · [恢复](badge-retain.csv)。区分梯度能量、实际写入方向和经过公共更新后的剩余量。

[600 步](badge-summary.csv) · [开发选择](badge-dev.csv) · [各簇](badge-per-group.csv) · [门槛](badge-rates.csv) · [6000 步](badge-long-summary.csv) · [逐流](badge-long-trials.csv) · [逐档通过](badge-long-rates.csv) · [配对差](badge-long-paired.csv)。hold 指未见模板，fit 指训练模板。E 后缀或 seed=0 指精确期望。worst 先逐步取最差簇，再对末百步及各流平均。正式通过必须逐步检查。
