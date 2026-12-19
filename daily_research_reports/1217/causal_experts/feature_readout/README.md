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

## 条件读出

当前缀读入一个新词，模型取这个词的向量与先前预测期望的差。越出乎预期、越依赖词表路径的词，可能得到越大的写入权重。写入强度的斜率和偏置都参与训练。模型对积累的状态做 RMS 归一化。第一组门调节四个基础块。另一组门调节展开后的特征。这里有 256 个候选，ReLU 之后保留最多 32 个。哪些坐标入选由记忆决定，当前上下文调节它们的强度。激活使用下一词损失训练。没有给这些坐标标过语义，也没有用稀疏自编码器给模型派发路由。

`study_gate` 给出四个基础门。四个值不用加到 1。`top_features` 给出当步乘过条件增益的前 8 个特征，按绝对激活量排序。激活量大并不保证对目标词的作用大。用 `--mode no_edit` 关闭整份记忆修正，仍保留回读。

以下示例把第一句的两种门替换为第二句的门。第一句的词表、记忆、入选特征集合和回读分布都保持不变。可把两句改成想比较的前缀。输入只保留最近 256 个词元。

```bash
python feature_probe.py "They played music in the" "They planted trees in the" --count 4
```

- `actual` 为模型实际概率。`no_features` 只移除高维特征修正，保留基础块。
- `gain_only` 只换高维特征的增益。`block_only` 只换基础块门。`both` 两组都换。
- `leading_gains` 只换 `--count` 指定数目的特征增益。按激活变化量乘对应输出列的范数排序。目标词不参与排序。
- `tv` 给出对全部词元的概率分布与原预测的总变差。候选词表中的 `address` 是回读贡献。可选 `--target " the"` 查看特定的单个词元。

这只是小模型的单例干预。供体文章与输入文章的末词、位置或话题都可能不同，不能据此断定某个特征仅有一种含义。
