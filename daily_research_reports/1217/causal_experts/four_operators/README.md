# 用一个前缀看两种预测怎样分工

这个包只做离线推理。模型从头读过52,650,496 个英文 BPE 预测目标。序列上限 256，有时会输出不连贯的短句。按下一个词元分布来比较两条路径，不能当作问答助手。

解压后在本目录运行。依赖 Python 3.10+、PyTorch 2.3+、NumPy 和 tokenizers 0.21.2。已有这些依赖时不需要网络。默认单线程 CPU。Linux 下可先用 `sha256sum -c SHA256SUMS` 检查。

```bash
python next_token.py "The package was shipped to Wellington. The shipping address was listed as" --top 5
python next_token.py "The package was shipped to Wellington. The shipping address was listed as" --mode fixed
python next_token.py "The package was shipped to Wellington. The shipping address was listed as" --mode public
```

每次输出含以下各项。

- `gate` 先列词表权重，再列回读权重。raw 使用模型直接预测的门。fixed 把回读的相对赔率乘以 exp(−1)。public 只保留同一模型的词表预测。
- `next` 对每个候选列出两项已经乘好门权重的概率，`vocab + address = p`。词表路径能提出前文没有的词。回读路径对相同 BPE 的所有可见位置求和，`positions` 从 0 数起。
- `--steps 6` 连续贪心生成六个 BPE。每步只读取已揭晓的词，长输入为输出保留空间，超出部分从左侧裁剪。可用 `--full` 比较重算整个前缀，或用 `--device cuda`。单个 BPE 可能仅包含部分字节，查看完整输出时以 `greedy_completion` 为准。
- `forecast.json` 标明训练版本、种子、权重和代码校验值。权重包不含优化器、语料和训练标签。训练采用 BF16 自动混合精度，示例按 FP32 运行，末位数值可能不同。

本模型的四个条件变换读取相同的文档记忆。每读到一个词，减去看到它之前的预测期望，再由学得的权重决定写多少。读出时，四个矩阵分别改写这份记忆。当前隐藏态与最近几个词的预测差决定使用比例。所有变换一起计算。这里的四个变换与主干中的稀疏 FFN 专家需要分别看待。

`operator_gate` 的第一个数是跳过变换的概率，其余依次是各变换的权重，合计为 1。`--mode no_edit` 关闭这部分文档修正，保留回读。`--mode public` 使用修正后的词表预测，去掉回读。两者均使用同一份已训练权重。

下面的命令固定同一段原文、记忆、总修正权重和回读概率。每次把全部修正权重交给一条路，观察同一个词的概率如何变化。

```bash
python route_probe.py "The gardener planted the seeds in the" --top 4
```

`actual` 是模型真实选择，`average` 是均分，`only_1` 等是强制单路。可用 `--target " the"` 额外查看单个词元的概率。目标只用于查表。不同种子里的专家编号无须对应，单句演示无法代表整个评估集。
