# 单头逐轮功能与跨任务干预

[事前记录与分析](../../../../research/small-model-moe/main/explore/1215_rank_function/log.md) · [结果口径](../../../../daily_research_reports/1215/rank_results/tables.md)

使用本地旧输入和 PyTorch 2.8。执行盘为 `/data/250010109/MoE_Router/experiments/1215_rank_function`。在当前目录复核时先阅读执行盘的 `inputs.sh` 和 `syncheck.json`。保留既有原始文件。需要完全复跑时用独立输出目录，避免改动旧快照。脚本沿用同级 1205、1204 和 1215 实验加载器。

1. `bash run.sh` 依次重放原模型、首末轮、能量与随机对照以及三轮和单轮参考。事后加密的档位及 95% 对照用 `bash refine.sh`。参数矩阵取 CPU 双精度奇异分解，模型推理用原有 BF16 混合精度，归一化损失用 FP32。
2. 在当前目录加载 `source env.sh`。用 `python reduce.py` 汇总。另用 `python phase.py` 读出原生输出谱和固定 10% 的相对改动。用 `python extreme.py` 对照均匀读取和关闭写入。输出中 0 轮表示所有轮同时改动。主网格不包含该极端对照。
3. 在同一环境依次运行 `python cases.py`、`python transfer.py`、`python defaults.py`、`python matched.py`。第二层删减采用原有 FP32，实现一步反事实时用 FP64。逐镇与逐题实现的同来源对照平均损失绝对差须小于 1e−10。
4. `bash qa.sh` 用原实验的 Transformers 5.3 和 FP32 重放完整答案。原列表从独立文档上提取，载入并复核奇异方向。用 `python summarize.py` 和 `python tables.py` 生成汇总。补充对照 `bash qa.sh amplitude.py` 必须与同一题序上的原始读数逐项相等。
5. 回到仓库根目录后，用 Node 运行本目录的 `meeting.cjs` 构建交互说明。运行 `validate.cjs` 前将 `RANKTMP` 指向临时检查目录。校验单文件离线加载和所有交互选项。

主要输入 ID 在执行盘 `check.json`、`syncheck.json` 中。各次使用的模型 SHA-256 存在同目录下。额外网格的实现见 `refine.py`，对应结果 JSON 的 code_sha 只记录公共前向模块。代码和数据汇总另做整体验证。无参数写回、训练或路由结构改动。
