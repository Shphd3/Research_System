# 显式参数重叠的双位置 Attention 合成实验

[Anchor](../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [E02 Protocol](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/protocol.md)

## 2026-12-11｜执行前记录

研究者确认 v1，并给定合成任务、双位置风险、重叠构造和训练条件。本轮核查总体梯度、显式参数化、两种随机批量和 D1 容量。预测是在固定 \(A=-0.016\) 时，\(\kappa=0.65\) 会使 D10 总体梯度首达步数约为无重叠的 \(1/(1-0.65)\) 倍。相同 \(\kappa\) 下，显式冻结与等效标量更新的风险轨迹应在双精度容差内逐步对齐。小批量可能改变跨模型总倍率。

已核对 v1、E01 交接和同题旧稿。总体梯度递推复用 E01 交接附录。旧稿提供相同的专家条件均值、两种全局批量和四个种子。恒杰仓库 12-09 前后的历史与可见脚本含 Loop、KV Softmax 诊断和状态机合成任务。在可访问目录中暂未找到匹配双位置半平方损失的独立原始脚本。显式前向和随机训练按 v1 编写，源文件就地保留。

代码与冻结配置在 `Projects/small-model-moe/code/1211_common_tail_synthetic_overlap/`。运行根目录为 `/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/`。

## 2026-12-11｜总体梯度与预检

E01 复算代码在冻结配置上得到 10,415、5,221、14,915 和 577 步，与参考值相同。原始完整精度的 \(A=-0.0159403839\ldots\) 只作舍入归因复算，主条件精确取 \(-0.016\)。

运行环境的旧 TensorBoard 需要将 Protobuf 切到 Python 实现。首轮预检发现整数直方图相除时退回单精度，修为显式双精度。再次预检发现记录目标值时仍携带计算图，修为保存脱离计算图的值。正式批量运行尚未开始，模型及优化条件无变更。

## 2026-12-11｜显式前向预检及总体梯度

预检已通过。展开样本与符号计数的梯度对齐，梯度能量、实际位移、公共敏感坐标和空专家更新检查通过。总体梯度显式训练完成全部八组，每步与独立标量递推比较 90 个簇风险。随后用同一代码和配置启动有限批量的 64 条训练轨迹。[总体梯度证据](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/population/summary.json) · [自动微分核查](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/audit.json)

## 2026-12-11｜合成训练完成

64 条有限批量训练全部达标。主算例 M1 对 D10 的配对样本效率为 \(25.77\pm0.16\) 倍（批量 4,096）与 \(25.41\pm1.02\) 倍（批量 64）。同一分差的 D10 有无重叠样本数比为 \(2.853\pm0.013\) 与 \(2.793\pm0.128\)。正式轨迹共 72 条，公共预测最大误差均为零。D1 按容量核查确定不可达。

补查了 Drive 的恒杰 12-09 原报告。其训练任务有 32 个候选位置和 12 种长尾身份。同目录未找到代码包。兼容的完整输入和专家样本均值按 v1 执行。本轮没有向原稿写入改动。[论文式报告](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/summary.md) · [执行证据](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/detailed.md)

## 2026-12-11｜理论补充与论文单图

按研究者补充要求，在报告第 3 节推导固定分差时的连续时间缩放，并给出离散 QK 更新的二次项。五个非零重叠条件的总体梯度首达比对 \(1/(1-\kappa)\) 的最大相对偏差为 0.0153%。使用同一批正式轨迹绘制一个坐标图。取批量 4,096 的实际样本数作为横轴，画出六个固定分差的 D10 条件和 M1 的最大条件风险。核对了 28 个作图首达点和三个着重标注的平均样本数。[论文单图及图注](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/summary.md)

## 2026-12-11｜E03 信噪比与学习率扫描登记

研究者授权复用 E02 双位置数据与显式重叠，分别扫描批量、SGD/Adam 与名义学习率。以 D10 无重叠对照识别纯参数缩放，以 M1 衡量含专家聚合的完整效果。本轮预测是在同一有效状态下，冻结所造成的均匀缩放会使批梯度信号和均方根噪声同比变化。M1 分块聚合的效果可能随专家收到的样本数改变。总体梯度给出没有抽样噪声的独立对照。

以 20,000 次全局更新作为统一预算。稳定定义为连续 128 次更新后保持 90 簇的共同风险门槛。延续 E02 的 QK 块更新限制。正式运行前核验 1× SGD、Adam 的偏差校正和先前批次记录。实验在本地 CPU 上执行。[E03 Protocol](../../experiments/08_common_tail_attention_overlap/E03_snr_lr_scan/protocol.md) · [运行目录](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan)

预检复现了 E02 原始批次流的开头。Adam 矩估计与 PyTorch 对齐。QK 裁剪、空专家参数与时钟均通过。固定状态 SNR 的首次输出遇到个别 QK 坐标块信号和噪声同时为零，改为显式记录未定义的 SNR。训练已经独立运行，沿用冻结配置。[预检](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/preflight.json) · [SNR 核对](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/snr_audit.json)

## 2026-12-11｜E03 完成

612 条训练轨迹和 180 个条件均有记录。按 128 步稳定判据，384 条轨迹通过，201 条达到预算，27 条触发发散判据。全部公共预测误差为零。纯重叠开关在三个共享有效状态的 SNR 比为 1.00。M1 的 SNR 随聚合与状态变化。批量 4,096 时 M1 相对有重叠 D10 的 SGD 样本效率，在固定 1×、各自最优倍率下分别为 25.77、7.53 倍。允许各自选优化器后为 1.63 倍。总体梯度 SGD 各自调优后仍有 7.51 倍步数比。[报告与单图](../../experiments/08_common_tail_attention_overlap/E03_snr_lr_scan/summary.md) · [原始证据](../../experiments/08_common_tail_attention_overlap/E03_snr_lr_scan/detailed.md)
