# 从其他商品和店铺迁移查询条件

[问题与运行记录](../../../../research/small-model-moe/main/explore/1216_ouro_condition/log.md) · [组会材料](../../../../daily_research_reports/1216/meeting_report/ouro_transfer/brief.md) · [E13 的变化估计](../1216_condition_loop/shared_change.py)

## 输入和复算

固定 ByteDance/Ouro-1.4B 574fa66cb8bf5abdc979642d01cf2b79b16bfab1。复用相邻 1216_ouro_rank 的 env.sh、inputs.py 和 replay.load_model，模型文件、分词器及 Python 依赖保存在其原执行目录。加载前按 assets.json 检查真实输入。仅本地前向。生成的表没有预训练频次信息。原始运行保存在 /data/250010109/MoE_Router/experiments/1216_ouro_condition/。

在当前代码目录 source env.sh。python prepare.py 会重建缺少的输入表并核对已有表。已有输出目录不覆盖。若完全重跑，设置新的 COND_DIR 目录，更新输入目录登记，执行资产检查，再依次执行以下命令。

```bash
python test_evidence.py
python dev.py
python run.py r1
python sites.py r2
python when.py r3
python crosscheck.py r4x
python analyze.py r1
python analyze.py r2
python verify.py
python cross_stats.py
```

在原执行目录只复核结果时，从 analyze.py 开始，无需 GPU。verify.py 重读表、位置、完整提问移植等价性和末位操作的来源。cross_stats.py 核对 r4x 的源文件、词元和独立表，重算 K/V 分轮效果。出图时将 OUT 设为持久交付目录，分别执行 python figures.py "$OUT"、python page.py "$OUT" 和 node check.cjs "$OUT"。page.py 读已审阅的 brief.md。check.cjs 输出三张 PNG 并检查两种屏宽的五个示例状态。

## 干预与文件口径

- tables.py 由 8 店 × 16 件商品组成。每张表有 2 店和 2 件商品。每个店组与一个商品组定义为独立测试交叉格。96 张来源表只使用另外 96 种组合，每种 4 问。测试的 32 种组合完全不参与估计。
- r1 使用末词。r2 使用独立新表，包含相同末词操作 end、只改店名 shop、只改商品 item、两词都改 both、完整提问区相加 spanboth 及等幅随机对照。原问题和干预均按相同四条码的同一排列评估。r2 的无历史主面板包含 64 张表。历史面板将两份提示中同一低频或高频格配对，分别为 32 表 × 4 问。每次提问史由 44 条没有码的店名、商品组成，1 和 21 是题前提及次数。每组都用同一套来源操作，两个历史方向在校准时等权。固定目标分析选择 rates.csv 中的 diag。answer 允许单改按各自目标计分。比较双改和单改必须固定 diag。strict 额外排除全词表第一并列。
- 观察 24、48、72 指非提前退出时首轮、第二轮、第三轮归一化之后。6、12、18 为首轮中途。instrument.py 不改 SDPA 计算结果。用已经位置旋转的 Q、K 和原掩码重算末词这一行概率，跨接下来 24 层和 16 头算术平均。四码位置中唯一最高记 hit。joint 为 hit 与最终全词表首选同题命中。注意力测量仅作读出。
- r3 使用 32 张新表，r4x 在相同表上增加交叉对照，并另取 32 张表复核。两次使用原句补全的第一组表完全相同，不能计为额外重复。r4x 的 repeat 和 wording 是同 32 张新表的两种措辞。先登记第一轮后只改提问店名的状态，再捕捉正常或替代路径中该词在每层的 K 和 V。由投影输出钩子逐层指定旧值或新值。未选择的新值均用原路径对应层的值固定。没有把新答案直接写入模型，没有改四条码或其他问题词位的投影。下游位置可以自然响应。两端点比较最终 logits 和三轮注意力读数必须逐元素相等。
- 对任意模式的两串数字，第一串指定哪些轮次发出新 K，第二串指定哪些轮次发出新 V。其余全部发出旧值。r4x/done.json 存完整映射。V4 仅第四轮给 V 新值，noV4 仅第四轮给 V 旧值。K 和 V 都在询问店名位置，与记录的码位置不同。每次保留模型运算量。
- 三类 rates.csv 的 diff 是按表等权的比例，lo 和 hi 是分组重抽区间。paired.csv 的 diff 才是两条件之差。使用 2,000 次重抽，同一表的 4 个问题保留在一起。区间条件于一个模型、同一校准集合、词表和模板。共同命中和反向、词位子集、不同问法均不能代替自然长尾训练中的迁移判定。

## 从同一轮状态分开看保留和旧店名回填

[追加记录](../../../../research/small-model-moe/main/explore/1216_ouro_condition/log.md) · [可切换复核题](../../../../daily_research_reports/1216/meeting_report/ouro_retention/index.html)

r5b 和 r6 依赖现有 r2 与 r4x。脚本创建新目录并拒绝覆盖，重新执行前应使用独立 COND_DIR，保留所需输入与上游输出。已保存批次的统计只需最后三步。在本代码目录 source env.sh，OUT 指向解释页所在目录。

```bash
python test_silent_path.py
python exits.py r5b
python retention.py r6
python retention_stats.py "$OUT"
python retention_page.py "$OUT"
node check_retention.cjs "$OUT"
```

- r5b 继承 r2/main 的 64 表。按 24、72、48 层的原始校准顺序寻址，每个位置只加一次该轮的变化。中间出口用归一化后的末词接原模型语言头。原生 exit_at_step 从零编号，内部仍会执行 4 轮。首批逐个出口对齐原生调用。最后一轮逐题核对 r2 的全词表首选和四码分数。不要把出口比较写成实测缩短计算时间。
- r6 继承 r4x。路径名称的三位依次对应第二、三、四轮。O 取原题路径，N 取第一轮后改店的路径，M 禁止提问中店名之后的词直接读该店名位置。M 时翻转遮挡下的 K/V 必须得到完全相同的最终 logits。两条全开路径核对自由运行，六种未遮挡的重叠设置核对旧结果。相同前缀的读数一致。没有重置其他位置，没有喂回读出的 token。
- 每个批次 16 问。保存的末轴 6 列依次为首选 token ID、全词表并列数、四个码的 logits。r6 路径数据的中间轴依次为第二、三、四轮。旧码在 label 格，新店同物在 label XOR 2 格，双改在 label XOR 3 格。表组等权配对重抽 2,000 次，种子 1216。paths_paired 的 gap 是新码减旧码的输出分数，比较方向是 lhs 减 rhs。repeat_items 的行号从零开始，解释页题号从一开始。
