# E01 训练与评测的复核入口

[问题](../../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [训练前约定](protocol.md) · [主报告](summary_cn.md) · [实验日志](../../../explore/1201_spectral_training/log.md)

| 项目 | 完成范围 | 原始记录 |
|---|---|---|
| 两跳面板 | 16,000/2,048/4,096 道训练、验证、测试题。按基础构型跨划分查重，生成编辑配对 | [面板文件与 SHA256](/data/250010109/MoE_Router/experiments/1201_spectral_training/data/manifest.json) |
| Qwen 与 L13 双路 | 三个种子四组共 12 个主训练；给定终点、直接读终点和两个学习率诊断共 4 个附加训练 | [每次训练与峰值显存](/data/250010109/MoE_Router/experiments/1201_spectral_training/split_analysis/runs.csv) · [拆分实现与数值校验](02_双路与注意力专家实现.md) |
| 后支与表征 | 前支/后支/原词面/SAE、改写后簇归属、FP32 读出和分支干预，原检查点与适配后分开 | [图与数值](03_推理过程与特征分群.md) |
| 专家 | 64 次每次 500 步的训练，包括完整任务、明示终点及统一映射对照；另有六组单步更新的受益比较 | [分组训练与区间](04_专家分组与长尾学习.md) |
| 额外读出 | 12 个最终检查点的同题 FP32 输出投影，无最高分并列；72 个 Wikipedia 窗口上比较零步与 500 步。早期 24 窗口记录单列 | [FP32 复查](/data/250010109/MoE_Router/experiments/1201_spectral_training/split_analysis/readout_precision.md) · [72 窗口明细](/data/250010109/MoE_Router/experiments/1201_spectral_training/split_analysis/wikipedia_generalization.md) |
| 计算与恢复 | 四个独立 H100 80GB reserved 作业全部成功退出。排队期间在本机 MIG 开始部分训练；中断恢复使用持久检查点。数值验证、留出预测与单机计时分别记录 | [125 项任务的命令、设备、起止与退出状态](/data/250010109/MoE_Router/experiments/1201_spectral_training/receipts/all_trials.json) · [同卡训练成本](/data/250010109/MoE_Router/experiments/1201_spectral_training/split_analysis/matched_training_cost.json) |

学习曲线同时保留前缀输入词元数、累计监督答案数、稀有组合样本数。一次优化器更新为 32 道题，每题监督一个答案，基础短题输入长 32 个词元，增加提示的实验另计输入长度。跨配置比较的正式统计限定在相同题面、相同样本顺序与相同更新预算内。模型文件、生成数据以及最后用于复现的代码与核心产出均可回溯。[模型资产检查](/data/250010109/MoE_Router/experiments/1201_spectral_training/model_access.json) · [文件校验和](/data/250010109/MoE_Router/experiments/1201_spectral_training/receipts/final_artifact_hashes.json)
