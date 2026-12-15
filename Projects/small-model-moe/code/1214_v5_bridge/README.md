# 从 E01 重叠到 V5 的学习判据

[问题](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [预测与当日记录](../../../../research/small-model-moe/main/explore/1214_v5_bridge/log.md) · [交付入口](../../../../daily_research_reports/1214/meeting_report/v5/README.md) · [原始运行目录](/data/250010109/MoE_Router/experiments/1214_v5_bridge/) · [作业清单](/data/250010109/MoE_Router/experiments/1214_v5_bridge/acp_receipts/jobs.csv)

## 从结果定位计算

每项的 detailed.md 引用各自的方案、比较分母、失败和结论边界。artifacts.csv 逐项给出标识、接口、来源、父项、程序及访问检查。程序和输入依赖路径在 [env.sh](env.sh)、[check_inputs.sh](check_inputs.sh)、[输入读回](/data/250010109/MoE_Router/experiments/1214_v5_bridge/inputs/preflight.json) 和每项对应的运行脚本。共享权重来自登记的执行盘。早期 A0 检查点需在可见的挂载上读取。

| 记录 | 主入口 | 复核和补充 |
|---|---|---|
| [E05 参数与位置](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E05_v5_bridge/detailed.md) | [static.py](static.py) 与 [statistics_bridge.py](statistics_bridge.py) | [位置导数](local_native.py)、[候选限制](visible_masks.py)、[平均 V](value_pool.py)、[自然词元](dclm.py)及[自然梯度](stream_grad.py) |
| [E06 回放与原生短训](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E06_public_replay/detailed.md) | [模型接口](paired.py)、[写入](replay.py)、[混合](mixed.py)、[扩展](mixed_ext.py)、[同剂量](mixed_match.py) | [续接](mixed_resume.py)、[同剂量统计](match_stats.py)、[公共预算](serving_limits.py)、[损失与整答](choice_precision.py)、[反例](choice_example.py) |
| [E08 代回更新式](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E08_v5_equations/detailed.md) | [积分](analytic.py)、[有限批量](finite.cpp)、[独立重放](check_finite.py)、[连续判据](finite_stats.py) | [状态替换](attribution.cpp)、[仅改公共重叠](overlap_only.py)、[配对复核](overlap_audit.py)、[V 的反馈](value_feedback.py) |
| [E07 中文名册](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E07_natural_bridge/detailed.md) | [中文字段](word_features.py)、[抽样与预热](word_task.py)、[训练](word_fit.py)、[固定字段](word_fixed.py) | [同剂量](word_match.py)、[先小后大](word_ramp.py)、[原始核验码](recover_codes.py)、[留出](word_transfer.py) |
| [E09 原生中文双记录](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E09_native_cards/detailed.md) | [题目](cards_data.py)、[局部几何](card_geometry.py)、[训练](cards_fit.py) | [延长](cards_long.py)、[长程读回](cards_long_stats.py) |

## 不启动训练的复核

从研究系统根目录执行。env.sh 沿用宿主 Python 与已安装的运行库。样本复核只需 Python 和 NumPy。命令逐题核对两份名册和首批文本、目标下标及码的一致性。它还检查红蓝条件概率、各分区抽样权重和所有 CSV。原训练首批码另有同规格整卡的百步核验。

~~~bash
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
(cd "$SRC" && sha256sum -c SHA256SUMS --quiet)
python -B "$SRC/verify_delivery.py"
(cd daily_research_reports/1214/meeting_report/v5 && sha256sum -c SHA256SUMS --quiet)
~~~

[材料索引脚本](materials.py)的 final 模式在已有登记的基础上检查清单与文件，更新 E05–E09 的 artifacts.csv 和本目录 SHA256SUMS。它对整套清单、产出脚本、输入约定和小文件核对 SHA-256。大文件按登记身份和长度检查，完整哈希由上游保存。执行记录由 [execution_records.py](execution_records.py) 组织。相关证据见[回执目录](/data/250010109/MoE_Router/experiments/1214_v5_bridge/acp_receipts/)。

## 重制演示

[表格导出](export_meeting.py)有 base、extension、fixed、long 四组。补充检验由各自的统计脚本生成，全部索引见[数据说明](../../../../daily_research_reports/1214/meeting_report/v5/data/README.md)。以下命令从已核验的表格与讲解文稿重制交付物，会写回当天的演示目录。依赖该机器的 Chrome、KaTeX、Puppeteer、中文字体，以及执行目录中独立安装的 PyMuPDF 和 python-pptx。演示成品离线可用。

~~~bash
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
export PYTHONPATH="$WORK/report_tools:$WORK/slide_tools:$PYTHONPATH"
python -B "$SRC/meeting_figures.py"
node "$SRC/render_figures.cjs"
python -B "$SRC/briefing.py"
node "$SRC/print_brief.cjs"
python -B "$SRC/check_booklet.py"
python -B "$SRC/powerpoint.py"
python -B "$SRC/verify_delivery.py" package
~~~

## 训练与运行记录

原始数据、权重与完整日志留在执行盘。作业清单逐个链接到实验约定。若要复算，先看对应回执里的实际参数、工作目录、资产检查和检查点。run_*.sh 和 [job.sh](job.sh) 是本次环境的入口。很多阶段引用冻结的上游路径并拒绝覆盖历史输出。新一轮需要新的输出标识与父项路径。复核和演示流程不会提交作业。
