# 注意力重叠与达标判据的核对页

[主讲三页](one-minute.pdf)　[含备查页](meeting.pdf)　[逐页讲稿](notes.md)

依据[12 月 13 日会前对接](https://drive.google.com/file/d/1iASFZoOor_6MQ-lrBBnwk1E2G8pUCccV/view) 09:32–10:34 和 30:28，先给实测，代回公式，检查不同精度，最后讲名册。另据[12 月 11 日会议](https://drive.google.com/file/d/1eQIbpEOhFxubRw_24-agMDiDqymMBWlV/view) 04:57、05:57、09:41 核对实际精度。本页提供基于原始记录的再次统计。实验本身及既定判据没有更改。优先级是结合结果给出的研究建议。

## 1　同一个公共任务，两个不同的被测量

令 \(g_t=\nabla_W[-\log p(y_t\mid x_t)]\)，目标是答案首词元。\(W\) 依次取第 7 层或第 19 层的查询矩阵、键矩阵、值矩阵，或联合的三块。以同页直接复制为要保护的能力。对复制样本求梯度 \(c_j\)，保留未中心化二阶矩 \(\sum_j c_j c_j^\top/128\) 的前八个特征方向，投影记为 \(\Pi\)。V5 假设公共任务已拟合，均值可以为零。二阶矩仍可识别公共梯度经常写到的方向。这些方向未必等于真实公共曲率的全部敏感方向。复制任务本身也没有保证已学稳。

**对齐 V5 的单簇写入。** 第 \(i\) 簇内题面等权。权重 \(w_i\) 取四个低热度候选池 296、284、158、133 归一化。A0 三阶段先分别计算比值，再等权平均。

\[
\widehat\kappa_{\mathrm{event}}=
\frac{\sum_i w_i\,\mathbb E_i\|\Pi g_t\|^2}
{\sum_i w_i\,\mathbb E_i\|g_t\|^2}.
\]

V5 的 V 增益由三个正交坐标构成。固定一个簇，其三个梯度分量都是同一个标量乘固定系数。只要合并后非零，先平均或逐题算能量都会得到相同的公共占比。自然模型两者差异很大，说明固定比例与参考方向准确对应的假设还不能直接移植。旧式把两处题面均方替换成各关系均值的平方。对历史比较保留它。单题统计也不能解释梯度是同向还是反向。

**对齐 SGD 的一次实际更新。** 在 E06 共享、同一步长、无动量的条件下，每批复制 12 题，四种问答关系各 1 题。令 \(C_b\) 和 \(T_b\) 分别为该批的复制与问答位置集合。

\[
G_{C,b}=\frac{1}{16}\sum_{j\in C_b}c_j,\qquad
G_{T,b}=\frac{1}{16}\sum_{t\in T_b}g_t,\qquad
\Delta W_b=-\eta(G_{C,b}+G_{T,b}).
\]

只投影 \(G_{T,b}\) 即可判断长尾写到了哪里。用整个混合批作分子会把公共样本自己的更新也算进去。对于已拆开的块，两项分别写进两个副本。未拆开的块继续相加。

\[
\widehat\kappa_{\mathrm{batch}}=
\frac{\mathbb E_b\|\Pi G_{T,b}\|^2}{\mathbb E_b\|G_{T,b}\|^2}
=\frac{\|\Pi\mu\|^2+\mathbb E_b\|\Pi(G_{T,b}-\mu)\|^2}
{\|\mu\|^2+\mathbb E_b\|G_{T,b}-\mu\|^2},\qquad \mu=\mathbb E_b G_{T,b}.
\]

展开平方后，交叉项因偏差均值为零而消失。四种关系独立各抽一道，所以 \(\mu\) 是四个关系均值之和除以 16。波动能量是各关系内方差迹之和除以 \(16^2\)。本批为分层配额抽样，不能直接套用把 16 个位置当作同分布长尾样本的公式。

[批梯度表](E06-batch.csv)中 per_question_pool 和 per_batch_exact 固定同一训练池。per_batch_stream 重用 14301–14308 的抽样顺序，将同一初始梯度组合起来。expected_batch_signal 和 expected_batch_variance 分别给出均值和波动的投影及总能量。E05_eval 为原始评价池及历史权重。没有直接观测训练全程的投影变化。所有比例均是能量之比。

## 2　代入哪个数，收益归谁

[配对门槛表](E08-sensitivity.csv)按同一个种子、同一门槛连接先前保存的轨迹。D 为 V5 原共享基准。copy_joint 只把 D 的重叠替换为 4.39%。copy_blocks 把三块分别替换。isolate 仅把公共重叠置零。M 还采用分组、分组步长和公共分差归零。Vhalf 在 M 基础上只把长尾 V 步长减半。M 和 Vhalf 本身都没有公共重叠，所以可在不同共享基准下用同一组分离轨迹作分母。QKonly 和 Vonly 保留了原先未拆模块的 65% 设定，只与原 D 比较。

公共局部曲率为 \(C\) 时，单次写入的理论保留比例是 \(1-\kappa+\kappa(1-\eta_C C)^k\)。刚写完是 1，长期且稳定时才趋近 \(1-\kappa\)。在单一系数、恢复充分、其余条件固定的简化梯度流中，只消除公共重叠的倍率约为 \(1/(1-\kappa)\)。代入 0.043895 得 1.046，与有限批量的 1.045 接近。此处没有把 7.00% 的跨簇批读数填进单簇公式。

first 为首次。start 为首个合格百步窗口的起点。confirm 为该窗口最后一步，比起点多 99 步。指标为基准时间除以方案时间，逐对计算再取中位数。双方未全部通过时留空，并列通过数。0.006 档进一步收紧已读准时的概率要求。若干流再次越界，因此持续倍率受波动影响。14 档复用相同轨迹，不构成 14 次独立重复。

## 3　什么值得拆

[名册逐流预算](E07-budget.csv)中 questions 为从公共起点到确认时见过的题数，including_warm 包含前 4,096 道预热题。训练总上限与达标题数分开列。题量是抽样次数，不能当作不同事实的数量。tail 统计实际触发长尾规则的题，记录中出现职业词但用不到它的题不算。

[参数成本](block-parameters.csv)按独立分支的矩阵元素数计。Qwen3-0.6B L19 的输入宽 1,024，查询头 16 个，键值头 8 个，每头 128 维。Q、K、V 分别有 2,097,152、1,048,576、1,048,576 个参数。拆分一块多一个副本。E07 仅计额外检索头。E09 仅计最后一层一个键值组、输入侧 32 维子空间的系数。按 FP32 每参数 4 字节给出理论增量，实际程序还要保存梯度与激活。活动参数、总参数、每步算力、端到端耗时须分开报告。

若两端均通过，设共享与分支的步数之比为 \(G\)，单步时间分别为 \(t_s,t_m\)。在不计固定开销且单步时间稳定时，墙钟倍率为 \(G t_s/t_m\)。预热、分支调度和路由开销要另外实测。Qwen 问答尚无两端都 8/8 的同质量倍率。当前建议以相同公共损伤限额和新事实检验共享调权、只分 V 与全分。

## 4　原始统计的对应位置

完整基础表在[前一版组会交付包](https://drive.google.com/file/d/1bCReM8YdYYqj7_Ur8p1ZHknxQXa4CpWr/view)的 data 目录。理论来源为 V5 第 3、4、5、7.7、9 节与[长文附录](https://drive.google.com/file/d/1jrgbYDPo1Rloyd9jHNpclFvqpg65_aIe/view)。外部材料需原有访问权限。

| 页码 | 对应文件或关键词 |
|---|---|
| 1 | a0-rank8.csv、mean-vs-each.csv |
| 2、8 | v5-kappa-window.csv、v5-individual.csv、v5-thresholds.csv、v1.csv |
| 3、7 | roster-ramp-trials.csv、roster-dose-summary.csv、roster-fixed-paired.csv |
| 4 | E06-batch.csv，现有 E05 梯度内积与 E06 抽样下标的只读复算 |
| 5 | update-effects.csv、update-projected.csv、after64.csv |
| 6 | qa2-sensitivity.csv、qa3-sensitivity.csv、qa3-endpoints.csv、qa3-paired.csv、qa3-public-limit.csv |
| 原生双记录 | badge-long-summary.csv、badge-long-rates.csv |
