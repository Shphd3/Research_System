# E04 · 执行记录

使用本机 H100 MIG 3g.40gb、冻结 BF16 权重，沿用 R1 模型加载器、post-block hook、抽样、PCA 算法和 seed 1130。主参考为 0.6B L13 和 2B L12；四组重建的解释方差和位置 0 能量占比均通过归档核对。新输入不重拟合。两分词器分别校验单词为同一独立 token，两个位置不自动插入 BOS。普通词核验、真实标题删除、位置平移、因果遮罩、层级干预、留词通道消融及移植均已运行。早层到 L2 的路径与多通道规模检查属于定位后追加检验。词身份为统计单位；后文和重复计算不算独立样本。小型 Python 依赖复用 R3 版本，模型来自本地缓存。

[脚本目录](/data/250010109/Research_System/Projects/small-model-moe/code/round4_first_token) 中依次为 prepare.py、probe.py（分别传 qwen06 和 qwen35）、channel.py、verify.py、mask_window.py、group_energy_control.py、path_check.py、summarize.py。prepare.py 使用 catalog 和 fit 两个入口。env.sh 指向本机运行时，依赖版本记录在执行目录的安装日志。[主报告及底表](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round4_first_token_mechanism/first_token_report.md) · [输入指纹](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round4_first_token_mechanism/input_hashes.json) · [校验](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round4_first_token_mechanism/validation.json)
