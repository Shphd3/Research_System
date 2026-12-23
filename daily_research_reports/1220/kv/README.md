# 循环 Transformer 的键和值需要保存什么

[从同一词位看 V6 重配与三位量化](guide.html) 可离线切换门权重和调节量化算例。复用下方冻结证据。

- Travel 在 L4 和 L6 的来源权重与只加新值的对照。[SVG](travel_gate.svg) · [PNG](travel_gate.png)
- 同样八个码值，直接编码与残差编码的刻度变化。教学算例。[SVG](eight_codes.svg) · [PNG](eight_codes.png)

**[阶段结论与证据边界](index.html)** · [缺测和恢复入口](../../../research/small-model-moe/main/explore/1220_kv/log.md#freeze-1220) · [两组长训只读快照](../../../research/small-model-moe/main/explore/1219_loop/long.md#snapshot-1220)

按星宇要求暂时固定。机制复核止于 d384 第 3000 步。6000 步权重存在，A11 未测。下方保留已制作的图，研究设计示意不代表相应终验已经完成。原有两组训练继续。

[问题与实验日志](../../../research/small-model-moe/main/explore/1220_kv/log.md) · [代码与核验](../../../research/small-model-moe/main/explore/1220_kv/implementation.md)

- [恒杰 V6 的十轮读写表](topology.svg) · [屏幕图](topology.png)。方块表示同一词位上新投影出的 V，绿点表示这份原始 V 仍参与后来的融合。读图时沿 L6 一列向下看，再沿 F6 一行向右看。
- [原模型与条件编码读写流程](pairedflow.svg) · [屏幕图](pairedflow.png)。右侧仍使用原来的注意力，F6 的 256 字节改为每个 KV 头 48 字节码和 2 字节行尺度。常量和整网成本另外核算。
- 同词读出在三个开发例子中的变化。[produce](sameword.svg) · [seasonal](seasonal.svg) · [cash](cash.svg)。每图左下角展示两处注意力差最大的查询头，右下角给出所有头作用后的真实下一个词概率。屏幕图为 [1](sameword.png)、[2](seasonal.png)、[3](cash.png)。[复算字段](../../../.research/runtime/1220_kv/analysis/a4_dev_001000.json)。
- [单请求与多请求的缓存账本](memory.svg) · [屏幕图](memory.png)。纵轴压缩策略，左图横轴是每请求的实际张量 MiB。右图零线下方表示三位矩阵的合计空间更少。5 份时差 32 字节，6 份才有可见差距。[账本](../../../.research/runtime/1220_kv/analysis/storage2.json)。
- [实验示意，固定 64 个位置，改变前文](source.svg) · [屏幕图](source.png)。先在另一段前文中重新算同一段原词，只交换绿色部分，再回到主文预测。
- [实验示意，跨窗口替换和等空间比较](distance.svg) · [屏幕图](distance.png)。上图按查询位置区分远近，下图按可保存的字节数比较两种寿命。
- [第 3000 步的五种 L6 改动](writers.svg) · [屏幕图](writers.png)。逐行看参与求和的量和保留的权重。右侧横轴为增加的下一词损失，竖线从零起。所有改动都保留了 K6、早期计算和缓存。
- [四位剩余量](pairfour.svg) · [屏幕图](pairfour.png) · [无旋转仿射三位](pairaffine.svg) · [屏幕图](pairaffine.png)。读后恢复发生在分支归一化前。
- [交叉比较九组续训](adapt.svg) · [屏幕图](adapt.png)。横看同一状态的四种缓存读法，竖看换了训练状态的差异。
- [名字互换以后，模型还选哪种颜色](binding.svg) · [屏幕图](binding.png)。第 3000 步远距离模板的第一组，颜色位置不变。每个颜色词的概率以全词表为分母。
- [同一检查点，L4 与 L6 的两种更新](roles003000.svg) · [屏幕图](roles003000.png)。蓝色只加新值、橙色只更新旧来源配比，左右轴一致。对照[第 1000 步](roles001000.svg) 和[小模型三颗](roles160.svg)。屏幕图为 [1000](roles001000.png)、[d160](roles160.png)。
