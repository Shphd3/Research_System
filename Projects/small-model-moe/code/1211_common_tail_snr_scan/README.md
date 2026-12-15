# E03 信噪比与学习率扫描复现

本目录调用同级 1211_common_tail_synthetic_overlap 的模型、数据生成器、SGD、理论频率与批损失。scan.py 增加 Adam、名义倍率和稳定窗口判定。整个扫描使用本地 CPU 和 FP64。需要 PyTorch、NumPy、SciPy、TensorBoard 和 Matplotlib。旧 TensorBoard 使用下方的 Protobuf 兼容设置。

在本目录运行。previous_run 是完成 E02 后保存至执行盘的原始运行目录。预检读取首个种子的两种既有批量计数，核对本轮生成器的前两个批次。

~~~bash
previous_run=/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python scan.py --previous "$previous_run" --out ./scan_outputs --workers 7
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python snr.py --out ./scan_outputs
python analyze.py --out ./scan_outputs --figures ./scan_outputs/figures
~~~

追加 --smoke-only 可单独执行预检。训练输出 result.json 按批量、种子与优化器保存。相同源码指纹的已完成分片可直接复用。第一次过线、连续 128 步达标的起点和稳定窗口终点均采用从 1 开始的更新步编号。trace.npz 的第 0 步是初始化条件风险。fields 记录数组最后一轴的字段。sample_counts.npz 的符号顺序为 ++、+-、-+、--。SGD 与 Adam 共用由批量和种子决定的抽样流。

| 汇总文件 | 内容 |
|---|---|
| runs.csv | 612 条轨迹的所有终点、状态、名义学习率、有效参数位移和裁剪比例 |
| grid.csv | 180 个条件的稳定数量、首达步数分布、参数位移及裁剪 |
| summary.json | 逐组最高稳定倍率、最优倍率和同种子数据效率 |
| snr_exact.csv | 固定有效状态下 SNR、梯度信号和噪声标准差的精确值。同一分块对应相同的十簇坐标。 |
| snr_empirical_check.csv | 独立 8,192 批的估计与精确值核对 |
| figure_points.csv | 单图数据与误差棒 |
| scan_audit.json、snr_audit.json | 轨迹和诊断验证回执 |

SNR 坐标为学习率和裁剪前的 \(\theta_R\) 批梯度。m1_same_A 是同有效状态、同公共分差的聚合诊断。训练采用 E02 中 M1 独立长尾 Softmax 的分差 0。总体梯度的噪声为 0。有非零梯度时 SNR 为无穷。梯度完全为零时 SNR 未定义。
