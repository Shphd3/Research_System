# 1223 全谱、同位强化与功能
[H23](../../problem_anchors/10_loop_mechanisms/H23_spectrum/anchor_cn.md) · [E23](../../experiments/10_loop_mechanisms/E23_spectrum/protocol.md) · [代码](../../../../../Projects/small-model-moe/code/1223_spectrum/)
## 执行前
2026-12-23T03:27:50+00:00 以本地时钟为准。HEAD 3755fb33e3f7257e75ebf0a20ec0dc9c17ece9c1。前置 Python 环境无 hashlib.file_digest，未生成资产表，改用原 sources.sha，见 assets23.py。只用本机现有权重，预测与预算见 E23。原始目录 /data/250010109/MoE_Router/experiments/1223_spectrum 。先执行 source Projects/small-model-moe/code/1223_spectrum/env.sh 。
### 01 语料、几何及同位复核
python -u "$ZC/spectrum23.py" 。主信号为解出全部方向，核对 48 个头×截断数值，另检查原生同值与配对。
首轮 geo.log 因 E22 未留 64 维，交集只有 36 个旧数，检查按 48 个中止。加入已留存的 4 维校验使旧交集达 48，保留 64 维新测。沿用原分界，输入和误差门槛不变。原代码留在归档 spectrum23_first.py。重试 geo2.log。
### 02 读者
两个时点各 48 项原截断值通过。128 词前缀 512 唯一，前20词共509种。各提示完整 3072 条候选问题含顺序，逐标签共 6144 个序列得分。执行 python -u "$ZC/function23.py"，用归档 E22 对照逐预测校验，逐批配平。见 read.log。
### 03 补充审计（事后，区别于主要预测）
在 6000 网页发现 L9 匹配低频层 SL 损伤小于 LL，独立审查指出部分贡献来自上文已经出现的目标。只作事后归因检查，按原匹配权重对同文重复和未重复词元做精确加法分解，保留全部组，查同轨 3000。比较原生 L8，避免将 L9 受控读 K8 当成原生。对主谱做固定分组留出重排、16/64 分界与相关信号稳健性检查。数据重放从原 DCLM 269 分片逐 token 核验 512 篇。不会修改分组阈值或扩训。
对重复解释进一步比较同词频桶（低或高）且同原始 NLL 档内，目标重复相对首次出现的损伤。档内两侧各至少 10 个目标，按两侧较小数加权合并，固定入档、逐篇重抽重算权重。另报告排除前 20 个词元相同的后续文档是否改变主结果。原生语料表全文已由 corpus23.py 独立重建。256 题族由八类各 32 组成，每族两句判断同标签，非同一数学问题严格改写。
事后重复诊断初次遇 10 目标小档在个别按篇重抽中缺侧。原代码 robust23_first.py 中止。按原两侧较小数权重，空侧档权重严格为零，零分母不参与均值。原始全体档与选取规则不变。
### 04 路径复核（事后）
L8、L9 上文重现词的预测差较明显。检查两层同一目标、同一注意力移动幅度时，直接给过往同一词元的总注意力是否随大到大组削弱而下降，能否排除仅仅移动了更多注意力的解释。保持协议组，逐行取两层所有五组共同可达的最小移动量，用 K8、F8 在两层各自的一次干预。检验 LL、SL、SS 和随机组，比较旧的各读者特有幅度，以独立逐词重放比对原结果，检查未来。用两时点原面板，未重复目标作 NLL 对照，低频按原生 L8 分箱两侧各至少 10。权重按较小侧重算。匹配后若动作未改变对上文同词元的读取，不能用重现目标敏感性证明复制。只针对 H3 读取做复核，不重选方向或修改主判据。

### 05 结果、限制和停止
2026-12-23 03:44 UTC。主运行 DONE_VALID。语义面板完成但能力门有失败，分支及主题特化主张未获支持。H1 有方向重合，H2 没有观察到测前所指的斜率放大，H3 在末段低频上方向相反。重复词元细分与路径检查 DONE_EXPLORATORY，已注明事后性质。仅 V7-Full 同轨两时点，未扩训。两个时点三项前向合计约 430 秒，路径复核约 17 秒，GPU 操作在 45 分钟预算内。按原覆盖条件停止。科学采纳待星宇裁定。

[汇报稿](../../experiments/10_loop_mechanisms/E23_spectrum/summary.md) · [详细解释](../../experiments/10_loop_mechanisms/E23_spectrum/detailed.md) · [离线图文](../../../../../daily_research_reports/1223/meeting_report/spectrum/index.html) · [输入](assets.txt) · [逐题关系](pairs.csv) · [分词和模板审计](corpus.txt) · [重算审计](check.txt)

- 几何与逐词 [全谱汇总](geo.csv) · [逐轴](axes6000.csv) · [系数](signals.csv) · [留出重排](rerank6000.csv)
- 语义 [有名称](plain6000.csv) · [无名称](fill6000.csv) · [能力](gate_plain6000.csv) · [配平](diagnostics_plain6000.csv)
- 网页 [主比较](web6000.csv) · [重复加法拆分](repeat6000.csv) · [难度匹配](conditional6000.csv) · [等量路径](path6000.csv) · [同轨复核](path3000.csv)。其余同名换 3000 可查。
- 源码、原始数组和表的校验 [outputs.sha256](outputs.sha256)。首次失败前的 spectrum23.py 保存在原始归档 spectrum23_first.py。冻结原始协议与代码见 [freeze](freeze.sha256)、[几何重试](geo2.sha256)、[读取](function.sha256)。不改原协议。
- 复算时在仓库根目录使用下列命令。无需新前向。数组 full、read、path 分别由 spectrum23.py、function23.py、path23.py 生成。生成器只在明确安排前向时使用。数据、旧版脚本、geo.log、geo2.log、read.log、path.log 与 proof.png 在 /data/250010109/MoE_Router/experiments/1223_spectrum 。

```bash
source Projects/small-model-moe/code/1223_spectrum/env.sh
python "$ZC/stats23.py"
python "$ZC/robust23.py"
python "$ZC/pathstats23.py"
python "$ZC/check23.py"
MPLCONFIGDIR="$ZW/mpl" python "$ZC/fig23.py"
MPLCONFIGDIR="$ZW/mpl" python "$ZC/report23.py"
node "$ZC/verify23.cjs"
```

网页资格独立重建命令为 python "$ZC/corpus23.py"。后续若获准，优先固定 K8、F8 读取环境，只换回 K7 同轴逐词系数。不要把本次降权损伤当作旧系数的替换损伤。
