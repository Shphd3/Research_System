# E10 · 局部监督与终点梯度

[Anchor](../../../problem_anchors/10_loop_mechanisms/H10_gradient_through/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

早监督只包含一位时，传梯度比截断的最终异或准确率为 99.67%/50.25%。早监督包含两位时两组约 99.98%。梯度截断被直接核验。

## 实际比较

同一两阶段网络和 2 数值瓶颈，早损失两个二元头，晚损失监督两个原始比特的异或，逐项等权。仅早第二目标随条件改变。即使截断仍训练晚组；验证早参数末端梯度精确为零。每臂六个同初始化和样本配对种子。

## 证据

[synthetic_review · H10.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H10.json)
