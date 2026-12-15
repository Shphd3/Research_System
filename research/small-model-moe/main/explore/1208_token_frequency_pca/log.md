# 词频与 Qwen3.5-2B 谱头激活

[研究 Anchor](../../problem_anchors/06_token_frequency_spectrum/anchor_cn.md)

## 2026-12-08　预置口径与启动

研究者要求拼接真实句子，使用至少两万条数据分析不同 token 词频在浅中深层前几个主成分上的激活频率，每个测点单独出图。复用冻结 DCLM 面板的全部 53,248 个不重叠文档前缀，每个取 64 个原生词元。每 4 个前缀用 EOS 连接成 260 位置，模型可读块内前文，插入的 EOS 不纳入 PCA/计数。发现集为原 sae_fit、sae_dev、build 合并的 32,768 篇，留出用 fresh 16,384 篇及 replicate 4,096 篇。只使用本机已有 H100 MIG 作冻结推理。输入资产 `analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204` 与 `model_qwen35_2b_base` 通过严格访问检查。

选择零基 L3/L11/L23，同为 full attention。测同一层的 Attention 分支 o_proj 输出（残差相加前）和 MLP 实际输入（Attention 残差相加及 RMSNorm 后）。先在发现集统计当前 token ID 次数并拟合全局中心与五个主方向。留出按未见、1–4、5–19、20–99、100–999、至少 1,000 次分层，以该 PC 发现标准差为分母统计绝对激活，区间为 ≥4、[2,4)、[1,2)、[0.5,1)、[0.25,0.5)、<0.25。每行分母是该词频档的留出词位数。高频主导和低频更强两者均开放；数据分块及层内归一化是重要边界。分 fresh/replicate 与排除片段首尾四词位复核，不把单个词元类型当作文档或语义频率。

实现入口 [measure.py](../../../../../Projects/small-model-moe/code/1208_token_frequency_pca/measure.py)。运行目录为 `MoE_Router/experiments/1208_qwen35_token_frequency_pca`。前向使用 Torch 2.8.0 和此前 Qwen3.5 核验过的 Transformers 5.3.0，模型为 BF16 且冻结。FP32 Gram 乘积关闭 TF32，累加、中心化及特征分解用 FP64。

完成。冻结前向及汇总耗时 268.6 秒。先读取 53,248 篇互不相交的原生词元前缀，逐文档对齐已登记的 token 哈希。发现 2,097,152 个词位，留出 1,310,720 个。六测点均可复算方差谱。每个测点各 PC 的统计行分母与分箱计数相加严格一致。L23 Attention 输出 PC1 的低频 1–4 次档强激活 18.35%，最高频档 0.80%，两份留出差 +17.57 和 +17.42 个百分点；去边界合并差 +17.15。L23 Attention PC2 则为 0.05% 对 9.19%。MLP 输入 PC1 三层均最高频档强激活率更大。每层每测点一张图与读表均存项目。[结果与图表索引](readout_cn.md) · [运行原始记录](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/run.log)

<a id="signed-pc8"></a>

## 2026-12-09　前 8 个协方差特征方向的有符号投影分布

沿用同一 [Anchor](../../problem_anchors/06_token_frequency_spectrum/anchor_cn.md)、Qwen3.5-2B、53,248 篇及相同拼接、发现和留出划分。前轮只保存五个特征方向，重新从发现表征的协方差求前 8 个方向。用发现均值中心化后计算留出原始带符号投影，轴不做方差归一化。每个测点单独画一张图，八条分布共享该测点的一条横轴。CSV 保留合并分布和原词频档、精确分位数与图外计数。每个测点展示范围约定为该测点 PC1 的 ±5 倍发现标准差。低幅往零集中、方向偏斜、混合峰值均可在这里被直接检查，不以绝对值分箱推断。严格资产核验通过，执行入口为 `measure.py --signed`，输出原始统计至 `1208_qwen35_token_frequency_pca/signed_pc8`。

首次运行完成协方差累加后，发现特征向量的符号对齐仍按旧版的 5 列索引，导致第 8 方向的求解阶段退出，未输出结果。已改为按本次实际列数对齐，保留 `initial_failure.log`，使用同一数据和模型重跑。

重跑成功。保持原模型和 2,097,152/1,310,720 个发现/留出词位，六个测点的前五个特征值、方向和中心均与原结果数值复核一致。每个方向的直方图箱数与图外数严格合计到 1,310,720，按频率分档也可逐箱汇总回总体。六张原始有符号分布图均通过独立单页矢量 PDF、字体嵌入、350 dpi PNG 和边界核验。L23 Attention 输出 PC1 有明显的正侧长尾，PC2 有双峰，PC8 的中央 90% 落在约 −1.11 到 +1.04。所有图的各方向图外占比最大为 0.3931%。[六张图与读法](signed_pc8_cn.md) · [正式运行日志](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/signed_pc8/run.log)。

<a id="full-spectrum-fit"></a>

## 2026-12-09　完整协方差秩谱的函数拟合

[研究 Anchor](../../problem_anchors/06_token_frequency_spectrum/anchor_cn.md)。用户要求比较协方差奇异值曲线的可拟合函数。沿用冻结 Qwen3.5-2B、六个测点、同段拼接和同样的 32,768/20,480 篇发现/留出划分。直接重算两个独立样本协方差的全部 2,048 个特征值，协方差为 PSD，故与它本身的奇异值相同。预定比较纯幂律、移位幂律、指数、伸缩指数、平滑折断幂律和带有限宽度尾缘的幂律。只用发现谱拟合，通过绝对原始尺度的留出 log-RMSE、谱头/主体/尾部误差和累计方差评价。函数是对这套数据与测点的经验描述。路径核验 `model_qwen35_2b_base` 与 `analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204` 均通过。

初次按原 FP32 Gram 计算谱尾时触发严格正值断言，原日志保留为 `initial_failure.log`。重跑使用同一数据、模型、hook，以 FP64 计算 Gram，保留全部原始特征值，区分数值分辨率以下的零谱与可取对数的正谱。

FP64 重跑完成，正式冻结前向和完整分解耗时 226.6 秒。使用 `full_spectrum.py` 生成原始发现与留出谱，十二个协方差均有 2,048 个可分辨的正特征值，迹与特征值和一致，发现谱前 8 个特征值相对上一轮的最大差为 0.00147%。`fit_spectrum.py` 比较七类函数。全谱留出 log-RMSE 在 Attention 分支输出从单幂律的 1.526–1.725 降为 0.113–0.160，在 MLP 输入从 0.161–0.205 降为 0.022–0.027。六测点最小值均为带尾缘修正的平滑折断幂律。L11 Attention 输出的头 8 维累计方差仍低估 5.82 个百分点。三层 Attention 输出的弯曲尺度贴住搜索上界。详见[公式、各测点参数、图及原始谱](full_spectrum_fit_cn.md)。

<a id="attention-input-signed-pc8"></a>

## 2026-12-09　Attention 输入前 8 个方向的留出投影

[研究 Anchor](../../problem_anchors/06_token_frequency_spectrum/anchor_cn.md)。根据追问补测零基 L3/L11/L23，直接截取 `self_attn` 接收的 `hidden_states`，即本层 input RMSNorm 之后、Q/K/V 投影之前。用原发现集拟合前 8 个 PCA 方向，用相同留出文档逐词位统计带符号投影，保留词频分档。不同作用位置可能有不同的峰形与偏斜，源零位和原始尺度沿用前次方法。沿用完整谱一轮核验过的同一模型和面板资产。实现为 `measure.py --attention-input`，输出独立目录 `attention_input_signed_pc8/`。

已完成，冻结前向及汇总 215.4 秒。发现及留出各为 2,097,152 和 1,310,720 个词位。三层前 8 个方向分别解释 16.37%、19.71%、17.10% 的发现集方差。24 条留出总体方向曲线的词位数逐方向回对全部留出，分词频各档逐箱汇总回总体，24 条曲线均无图外词位。三张图均检查了渲染、350 dpi PNG、单页全矢量 PDF 与字体嵌入。[三张图、读图和统计 CSV](attention_input_signed_pc8_cn.md) · [正式运行日志](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/attention_input_signed_pc8/run.log)

<a id="uncentered-svd"></a>

## 2026-12-09　全层原矩阵 SVD 与第一方向主导度

[研究 Anchor](../../problem_anchors/06_token_frequency_spectrum/anchor_cn.md)。沿用冻结 Qwen3.5-2B-Base、文档拼接、相同留出 20,480 篇 DCLM 前缀（1,310,720 词位），使用全部 24 层的 attention/mixer 输入、分支输出和 MLP 输入。原矩阵每行是一个词位，保留均值，FP64 分块累加 \(X^\top X\)，对角化后开方得到原矩阵 SVD。同步比较同位置的中心化矩阵。主要描述量为首分量平方能量份额、第一与第二奇异值之比，以及首方向中均值投影所占能量。若原矩阵首方向尖峰伴随较大的均值贡献，在中心化后消失，支持共同偏移解释。若中心化后仍有显著的头部集中，说明词位间变化也有强主方向。数值作为连续量报告，覆盖层类型和测点，不设事后统一阈值。资产 `analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204` 与 `model_qwen35_2b_base` 均通过严格路径核验。执行及原始谱进入 `1208_qwen35_token_frequency_pca/uncentered_svd/`。

正式运行完成。`uncentered_svd.py` 用原冻结模型环境、本机 H100 MIG、batch 24 执行，234.1 秒。72 个测点的原矩阵各得到 2,048 个正奇异值。三层 Attention 输出和 MLP 输入的全中心化谱逐项复现上一轮留出结果。首方向能量份额及首两奇异值之比由逐秩 CSV 独立复算一致。Attention/线性混合器输出首方向原始能量范围 9.61%–60.54%。L23 保留均值时为 49.88%，去均值后为 10.46%，原首方向能量的 95.31% 可由样本均值投影解释。L15 去均值后首方向仍捕获 56.34% 的方差。两张图渲染检查通过，均为独立单页矢量 PDF 带嵌入字体及 350 dpi PNG。[两张图、逐层指标及完整谱](uncentered_svd_cn.md) · [运行回执](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/uncentered_svd/receipt.json)
