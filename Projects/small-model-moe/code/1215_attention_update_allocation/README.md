# Attention 的哪些更新应由专家接收

[研究问题](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/anchor_cn.md) · [实验记录](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/summary.md) · [冻结方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/protocol.md) · [运行日志](../../../../research/small-model-moe/main/explore/1215_attention_update_allocation/log.md) · [离线报告](../../../../daily_research_reports/1215/attention/1215_Attention拆分与长尾学习.html)

本目录保存方法与复核入口。代码在多轮结果之间发生过修订。复查原训练时按执行快照锁定，实验结论以正式记录为准。

## 先核对已经算过的结果

从仓库根目录执行。第一段不导入 PyTorch。`recheck_tables.py` 直接核对分组和逐次对照。`evidence.py` 可从归档重建正式索引，通常无需重建。

```bash
C=Projects/small-model-moe/code/1215_attention_update_allocation
D=/data/250010109/MoE_Router/experiments/1215_attention_update_allocation
P=daily_research_reports/1215/attention
python -B "$C/recheck_tables.py" "$P/tables"
sha256sum --check --status "$D/registered/approval.sha256"
sha256sum --check --status "$D/reviews/analysis_code.sha256"
(cd "$D" && sha256sum --check --status reviews/reductions.sha256)
(cd "$D/inputs" && sha256sum --check --status identity.sha256)
```

[实测表](../../../../daily_research_reports/1215/attention/tables/README.md)列明分母、缺失和正负号。[覆盖记录](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/coverage.csv)中每个执行盘相对路径都从 D 开始。[资产清单](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/artifacts.csv)列出输入、快照、正式和技术分支。`reviews/verified_runs.csv` 用 `directory` 匹配每个分支的 `result.json`、`final.pt` 和 `tensorboard/`。`reviews/workers.csv` 与 `acp_receipts/certificates/` 核对设备、作业身份、终态和失败。

## 实际推理

[合成例题](../../../../daily_research_reports/1215/attention/README.md)可在普通 PyTorch CPU 环境运行。若使用本工作区的依赖，先执行以下准备。环境只在当前 shell 生效。原生 CPU 推理使用官方 Qwen3 本地权重，全过程离线。

```bash
runtime=$(mktemp -d)
tar -xf "$D/env/runtime.tar" -C "$runtime"
export ROOT="$D"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$runtime:$C:$C/../1204_attention_cluster_hypothesis"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false
python -B "$P/demo/demo.py" --cell 80 --form 3
python -B "$C/split.py"
python -B "$C/verify_attach.py"
```

[真实模型接入](../../../../daily_research_reports/1215/attention/method/METHOD.md)使用 [attach_word.py](attach_word.py) 和 [local_write.py](local_write.py)。本次 `endpoint` 可用 `$D/repair-r8/stream0/wordCal_0.0003/final.pt`。其余流依次改为 stream1 到 stream3。第 0 流只是接口示例，未按复测结果择优。通过 `torch.load(..., weights_only=True)` 读可信的本地终点。应用时只加载 `state` 中的增量。`verify_attach.py` 复用第 0 流已经评价的第一篇文档，核对原生 HF 调用、56+8 缓存、首选词、异常退出及原模块恢复。不支持请求并发。

## 代码与证据的对应关系

| 要核对的部分 | 代码 | 执行目录或结果 |
|---|---|---|
| 数据校验、原生前向 | [preflight.py](preflight.py) · [qwen.py](qwen.py) · [check_context.py](check_context.py) | `inputs/` 的九份身份文件。实际输入加载还调用相邻 1204 目录 |
| PC2 位置、替换和重合 | [pc.py](pc.py) · [pc_vocab.py](pc_vocab.py) · [pc2.py](pc2.py) · [check_pc_packs.py](check_pc_packs.py) | `pc-r1`、`pcverify-r3`、`analysis_pc-r1` |
| 方向与归属 | [split.py](split.py) · [real.py](real.py) · [transport.py](transport.py) · [steps.py](steps.py) | `rep-r2`、`transfer-r3`、`checkreal-r3`、`steps-r6`、`real_results` |
| 多位置的抵消与门初始化 | [cancel.py](cancel.py) · [router_repeat.py](router_repeat.py) | `reviews/cancellation.csv` 与 `repeat_summary.csv` |
| 合成训练 | [world.py](world.py) · [tiny.py](tiny.py) · [synthetic.py](synthetic.py) · [s2.py](s2.py) · [modulate.py](modulate.py) | `syn-r2`、`newtest-r4`、`modtest-r6`。各自开发集、正式集及操纵条件均有自己的目录 |
| 换词位和语序 | [positions.py](positions.py) · [syntax.py](syntax.py) | `reviews/positions_*`、`syntax-c1`、`syntax-c2` |
| 幅度、保持与重放 | [fold_syn.py](fold_syn.py) · [harden.py](harden.py) · [calibrate.py](calibrate.py) · [rehearse.py](rehearse.py) · [single_gain.py](single_gain.py) · [transfer_gain.py](transfer_gain.py) | `reviews/calibration_*`、`memory_*`、`where_*`、`external_*` |
| 真实文本更新 | [ntp.py](ntp.py) · [native.py](native.py) · [ranks.py](ranks.py) · [repair.py](repair.py) | `ntp-r3`、`ranks-r6`、`large-r6`、`repair-r8`。后者组合 75 个旧分支与 9 个补齐分支 |
| 部署与旧题保护 | [serve.py](serve.py) · [packed.py](packed.py) · [deploy.py](deploy.py) · [word_eval.py](word_eval.py) · [guard.py](guard.py) | `serve-r8`、`deploy-r10`、`word-r10`、`guard-r11`。N7–N9 复用已有训练状态 |
| 运行和审计 | [job.sh](job.sh) · [run.py](run.py) · [telemetry.py](telemetry.py) · [audit.py](audit.py) · [certify.py](certify.py) | `registered/<阶段>/code.sha256` 与同目录中的原始程序、`reviews/verified_groups.csv` |
| 分析与交付 | [bridge.py](bridge.py) · [export_tables.py](export_tables.py) · [report.py](report.py) · [render.cjs](render.cjs) · [package_delivery.py](package_delivery.py) | `reviews/` 和每日交付目录。`read_*.py` 从每阶段原始文件计算逐臂表 |

从已有逐分支读数重建报告时，依次用 `bridge.py`、`check_pc_packs.py`、`export_demo.py`、`export_tables.py`、`figures.py`、`method_figures.py`、`gain_figure.py`、`natural_figure.py`、`guard_figure.py`、`report.py`。前置表与手写说明保留在对应目录。`node render.cjs svg` 和 `node render.cjs page` 需从仓库根调用脚本完整相对路径。前者检查图边界和标签，后者覆盖两种视口与所有组合。`package_delivery.py` 专门从白名单制作交接包并复核解压副本。`check_registry.py` 会重新读取约 62 GB 的已登记结果验证摘要。

重新提交训练不属于验收步骤。原始版本、环境、计划和平台入口保存在每个 `registered/<阶段>/` 下。原始目录有防重写保护。技术失败与已完成的分支都要保留。
