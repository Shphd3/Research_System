# 本地复算入口

[测前与测后记录](log.md) · [判断依据](result.md) · [源码](../../../../../Projects/small-model-moe/code/1221_link/) · [权重和语料核验](../../../../../.research/runtime/1221_link/access.log) · [本轮摘要校验](artifacts.sha256) · [独立复核](../../../../../.research/runtime/1221_link/verify.log)

冻结输入为 hrj_loop13_loop_1213_1219、hrj_loop13_loop_1214_1219、hrj_loop13_loop_1215_1219、hrj_tune_loop_1213_1219、hrj_B1_tokens1219、hrj_loop13_tok_1219、hrj_gpt2_tokenizer_1219、loop_v6d384c_full_030518、loop_v6d384c_latest_030518、kv20_dclm_panels。严格资产检查命令在 [inputs.sh](../../../../../.research/runtime/1221_link/inputs.sh)。[输入校验清单](../../../../../.research/runtime/1221_link/input.sha256)和 [DCLM 原文校验](../../../../../.research/runtime/1221_link/c.sha256)保留。

[本机原始归档](/data/250010109/MoE_Router/experiments/1221_link/) 中 hrj 各 256 × 114 × 2 × 16，dclm 各 256 × 210 × 16。v6 对应 transfer 和 local，横轴为 names 中的干预。b 开头文件里 h 是查询状态，y 的最后三列是两个候选的分数和正确词全词表损失。relations.jsonl 按模板、组、题型、查询人、a、b、u 排列。没有以 GPU 作业状态代替结果。

单个方法的 CSV 值都是相对本模型 native 的平均增损。带减号的比较按左项减右项读取。A 中 CS-gain 专指只存四组减补偿后。A 的 rawSoft-rawS 与 C 的 rawS-rawSoft 顺序相反。lo/hi 为按篇区间，错配异文优先用相邻两篇为单位的 pair_lo/pair_hi。R 指轮次，S 为对齐，CS 为两侧均值替换，CK、CV 分别仅替换 K、值均值。D 的 last/four 分别只作用于 L9 和作用于 L6–9。B 的 full0、full1 分别是 Mix 两模板。E 中 F4、K8 数字为块数，KF4 每侧四块。模型间比较仅作重复观察。

## 只读复算

从 Research_System 根目录执行。第一段校验现有证据和均值，不使用 GPU。第二段从逐词分数重新统计到新目录。第三段仅记录从头执行的方法，会使用 GPU 和新的归档路径。需先建立该轮同等环境。

```bash
C=Projects/small-model-moe/code
U=$C/1221_link
LL=research/small-model-moe/main/explore/1221_link
R=/data/250010109/MoE_Router/experiments
export OUT=$R/1221_link W=$R/1219_v6_long/reserved384c B=$R/1219_loop TD=.research/runtime/1220_kv/data
export PYTHONPATH=$PWD/$C/1220_relation:$PWD/$C/1220_kv:$PWD/$C/1219_loop:$PWD/.research/runtime/1219_value_test/deps:$R/1205_looped_layer_exp1/input/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c "$LL/artifacts.sha256"
python "$U/verify.py" "$OUT" "$LL"
```

```bash
dest=$(mktemp -d)
python "$U/analyze_a.py" "$OUT" "$dest" hrj
python "$U/analyze_b.py" "$OUT" "$dest"
python "$U/decompose.py" "$OUT" "$dest"
python "$U/analyze_c.py" "$OUT" "$dest"
python "$U/analyze_d.py" "$OUT" "$dest"
python "$U/locality.py" stats "$dest"
```

```bash
export OUT=$(mktemp -d "$R/1221_link_rerun.XXXXXXXX")
python "$U/route.py"
python "$U/rel.py" panel
python "$U/rel.py" run
python "$U/crosscheck.py"
python "$U/transfer.py"
python "$U/locality.py" run "$OUT"
```

## 完整性与失败记录

A、C 原生分数重放最大偏差分别为 0.000025、0.000035 以下。B 最大偏差低于 0.000011。D、E 的逐词损失最大偏差均低于 0.000012。核对四行加 log(32) 与重复均值等价、未来遮罩、同问题目标和候选位置、两模型文章顺序和拟合/测量分隔。D、E 同时改 K 可能改变 V₀ 的读取权重。D、E 的位置范围均小于滑窗，不能外推到超过滑窗的长文。

[第一次 C](../../../../../.research/runtime/1221_link/c.failed.log) 在读取数据时错误切分 Unicode 行，[原代码](../../../../../.research/runtime/1221_link/c.first.py)保留。仅改按物理行读取。[第一次 D](../../../../../.research/runtime/1221_link/d.failed.log) 把长度 1 的历史与长度 16 的后缀堆叠，[原代码](../../../../../.research/runtime/1221_link/d.first.py)保留。修正后每个历史槽均取完整 16 词位。两次异常均在产生该项有效结果前发生。[A](../../../../../.research/runtime/1221_link/a.log) · [B](../../../../../.research/runtime/1221_link/b.run.log) · [C](../../../../../.research/runtime/1221_link/c.log) · [D](../../../../../.research/runtime/1221_link/d.log) · [E](../../../../../.research/runtime/1221_link/e.log)

第二段复算的六张表已经与保存版本逐字节核对，[复算日志](../../../../../.research/runtime/1221_link/rescore.log)末行为 verified。图解源文件为 [brief.py](../../../../../Projects/small-model-moe/code/1221_link/brief.py)。该脚本接收统计目录和输出目录，另用 PaperDraw 的 screen 子命令生成 PNG。
