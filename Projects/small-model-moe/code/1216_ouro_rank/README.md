# Ouro-1.4B 的四轮注意力截断

[问题](../../../../research/small-model-moe/main/problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [跑前预测与实测记录](../../../../research/small-model-moe/main/explore/1216_ouro_rank/log.md) · [R4 代码](../1215_rank_function/) · [R4 原表](../../../../daily_research_reports/1215/rank_results/boundaries.csv)

## 想区分什么

同一层的参数每一轮都相同。输入会变。我们检验每次调用对这些方向的依赖会不会变。权重谱、原生输出谱与最终预测损伤分别记录。激活有效秩小、权重能截断、前一轮 K 可以替代当前轮 K 是三个独立命题。本次只测前两项。

|R4 入口|沿用的计算|本次实现|
|---|---|---|
|loop.py 的 weightbank|按整块投影权重做 SVD。每层独立分解一次|factor.py 与 measure.py 的 build_bank。FP64 完整重建误差小于 1e−9，截断后转换为原 BF16|
|loop.py 的 measure|只改一次调用，配对比较最终交叉熵|replay.py 保存 96 个输入。实际解码层用 CUDA Graph 重放。拷入截断值后立即恢复原矩阵。只读磁盘权重|
|phase.py|均值中心化后计算协方差谱的熵指数|measure.py 的 collect_kv 与 representations.py。K 取旋转前，V 取读取前。合并 16 个头。比较相邻轮相同位置的余弦|
|reduce.py 第 69 行|最后一次超标之后的第一档|rankstats.py 的 stable 和 reduce.py 的独立复算。配对重抽单位改为每篇文档，区间按离散经验分布取分位数|
|refine.py|按估计边界加密的思路可复用|首轮全表共用 12 档，未运行自适应加密。所有过线秩都依赖测试网格|

R4 第四轮 Q 的最小实测档为 16。K 在 96 失败、128 过线。K 第三轮最低只测到 128。R4 只在部分轮次加密。因此要分清“≤128”和“128 是过线档”。R4 的单头手写注意力、GPT-2 词元、频率标注和文档掩码均未移植。

## 复算路径

1. 在项目根目录下使用 bash。源码目录记作 CODE。执行盘由 env.sh 中的 OURO_DATA 指向。具体输入见 assets.json 和执行盘 input/panels.json。配置与权重来自 [固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)。核对原始文件 model.safetensors 的 SHA-256，预期值在 inputs.py。环境沿用 R4 的 PyTorch 2.8.0+cu128，另加与官方源码匹配的 Transformers 4.55.0、huggingface-hub 0.34.4。脚本只加载本地文件。
2. 执行 python -B "$CODE/test_stats.py" 检查统计。source "$CODE/env.sh" 后执行 python "$CODE/test_replay.py" 检查随机小宽度模型。独立工程验收使用原生 forward 钩子按调用序号截断，和缓存重放逐篇相等。正式模型每组重复验证原生、第三轮第 12 层 K 保留 128、第四轮全部 V 保留 1536。
3. 使用 bash "$CODE/run.sh" 新运行名。脚本先检查三项输入。已有目录会停止。首次运行从完整文件生成分解。若已有分解缓存，须逐矩阵核对原始字节 SHA 与 FP64 重建。运行时不要并发改写共享的输入与缓存。
4. measure.py 先查 A、B 整轮，再查 A 逐层。每个样本由 129 个词元产生 128 个预测位置，按文档严格配对。输入不跨文档，关闭 KV 缓存、混合退出和提前退出。显式使用第四次读出，交叉熵在模型外部计算。对每次反事实，保留首个修改点之前的输入，之后使用新状态一路算到第四轮。模型加载后不训练。representations.py 读取独立的原生协方差。reduce.py 复核 416 条曲线各 12 档。
5. 表格文件在执行盘运行名目录下。rows.csv 的 layer=0 表示同一轮 24 层一起截断，1–24 表示单层。loop 为 1–4。stable 为达标秩。lower_tested 与 lower_delta 给相邻低档。lo、hi 为 2,000 次按文档重抽的区间。curves.csv 存平均增损与标准误，kv.csv 存原生表征，weights.csv 存按平方奇异值计算的谱和能量，contrasts.csv 存相同秩整轮 ΔV−ΔK。逐篇差值在 curves.jsonl。done.json 包含恢复检查和校验和。
6. 用 python "$CODE/report.py" 运行名 当日交付目录 标题 构建离线查表。node "$CODE/verify.cjs" 报告路径 检查手机与桌面交互。无路径时只检查内存中的人工测试输入。

验收可使用 python "$CODE/audit.py" 运行名。用 python "$CODE/layer_table.py" 运行名 当日交付目录 汇出中文 96 行表。report.py 构建本次查表，说明文字对应本次已验收结果。切换模型与输入时要重新审核这些结论。
