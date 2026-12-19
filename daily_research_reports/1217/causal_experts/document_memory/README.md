# 用一个前缀看两种预测怎样分工

这个包只做离线推理。模型从头读过约 5265 万个英文 BPE 预测目标。序列上限 256，有时会输出不连贯的短句。按下一个词元分布来比较两条路径，不能当作问答助手。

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


`arch.arm` 为 `gridpast1` 时，回读部分有 1 路。`gridpast` 对应 4 路，所有读头共享 128 维总宽度。回读门总量是 `gate` 除首项以外的和。若名称以 `hybrid_` 开头，词表在输出前还执行了低秩改写，`--mode no_edit` 仅关闭这项改写，仍可回读；`public` 保留改写并关闭回读。在其他版本中 `no_edit` 与原始预测相同。
若 `arch.arm` 以 `study_` 开头，模型还会根据文档已揭晓的词修正词表概率。用 `--mode no_edit` 可以在保持回读的条件下关闭这部分记忆。用 `--mode public` 只去掉最后的回读混合，保留修正后的词表概率。两者都不是另训的普通 LM。输出 `study_gate` 为各组读出系数，在 0 至 2 之间，合计无需为 1。读到每个词时，模型用看到这个词之前的预测计算本次写入。每段新输入从空记忆开始。
