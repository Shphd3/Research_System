# Conversation Memory — 冻结语言模型的逐层表征与句内 KV 合并

Conversation name: 1212-表征分析｜冻结语言模型的逐层表征与句内 KV 合并
Conversation ID: `01a2692b-bc4c-7431-bb43-70d0de5472c3`
Processed by: Codex (harness: Codex desktop; model: gpt-6.3-astra)
Created at: 2026-12-12T07:44:16Z
Latest update at: 2026-12-13T12:16:52Z
Continues from: [1210 冻结表征分析](../1210-小模型-loop-共享-kv-与上下文路由的冻结表征分析/memory.md)
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `archive=/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis` · `models=/data/250010109/model_cache` · `shared=/data/share`

## 2026-12-12T07:44:16Z — 两轮组会与既有实验交接

- Summary: 从“粗语境怎样指回具体事实”收束到一个可检验问题。在普通冻结语言模型的同一层里，合并已结束句子的历史 KV，能否比等预算错位分组更好地保留答案细节？会议观察、实验结果和 AI 建议分见[项目笔记](../../../../research/small-model-moe/main/research_notes/1212_sentence_kv.md)。此前按章节检查检索的建议仍见原问题。
- Current work: 研究者本轮要求归档、核实既有结论、规划最近一步和建立会话记录。原 ZIP 与全部 17 个成员已在共享盘保存。核对了 1210 的 Qwen3-0.6B-Base 权重、分词器与原回执，复算了旧四位置回填和配对定位数字。尚未核到睿钧句内相似度的脚本。没有新模型前向、代码修改或训练。提示词及旧授权仅供追溯。
- Next action: 若继续本题，先用同一 0.6B 基座确定原模型能随配对事实改变答案的检验方式，再对齐 L3、L13、L23 的原样、按句、错位三组比较。首批范围是 AI 建议。须区分按句真正缩短缓存与旧四合一均值回填。8B-Base 只作后续复核候选，K1/R4 是独立跨轮证据。未确定损失容许界限前只能报告差异。新执行依据研究者当轮指示和项目流程。
- References: [新对话入口](continuation.md) · [归档和校验](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/README.md) · [项目导航](../../../../PROJECTS.md) · [问题 07](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [原始运行、样本和方法](../../../../research/small-model-moe/main/explore/1210_frozen_context_kv/log.md)。

## 2026-12-12T09:20:33Z — 原文、层间 CKA 与语义对应

- Summary: 研究者明确把原 ZIP 主入口放在 [System 每日报告](../../../../daily_research_reports/1212/README_cn.md)，要求固定原文、比较层间与句内几何、把语义变化连到答案。[参考对话](chatgpt-conversation://6b1cabf2-ee30-83e8-b541-95663579571e) 是来源。前一条记录的“没有新模型前向”和直接做三层合并的草案仅描述当时状态。
- Current work: 按研究者追加授权完成本地 Qwen3-0.6B-Base 的全 28 层冻结前向、句界对照、换柜与换人问答。未训练、未干预缓存。先读[四步分析报告](../../../../research/small-model-moe/main/explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md)，结论和计数回查[日志](../../../../research/small-model-moe/main/explore/1212_representation_geometry/log.md)。当前没有新作业。
- Next action: 研究者明确本轮止于观察。AI 建议后续先检验单层 V 回填，保留原位置，按句和错位同题比较。8B-Base 只作后续候选。跨轮、训练和压缩均不从本记录获得授权。
- References: [新对话入口](continuation.md) · [问题 07](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [可复核数据](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/)。

## 2026-12-12T09:31:30Z — 本科生可独立阅读的报告

研究者要求从问题起源和原文故事引出分析。首读[12 页报告](../../../../daily_research_reports/1212/2026-12-12_句内相似性与具体事实读取.pdf)。[正文及证据](../../../../research/small-model-moe/main/explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md) 解释同一故事、跨文章检验和下一步。示意反例单列，本次成文未增加模型运行。

## 2026-12-13T07:23:18Z — 从相关观察到定向表征替换

- Summary: 研究者随后要求运行冻结表征交换，先看结果再讨论压缩。先读[两轮合读报告](../../../../daily_research_reports/1213/2026-12-13_从表征相似性到事实读取.pdf)，用同一段相机、外套与柜色区分位置排序、最终预测和组内差异。
- Current work: 0.6B 上 E02 已结束，共享位置编码索引修复后小批、正式和事后整段复核均完成。没有运行中作业。
- Supersedes: 上一日仅观察的阶段状态由[问题 07](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md)与[执行日志](../../../../research/small-model-moe/main/explore/1213_qkv_interchange/log.md)更新。尚未训练、做均值回填或缩短缓存。
- Next action: 与研究者讨论[按人和位置拆开的下一次比较](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/README.md)。科学判断和新运行范围回查当前指示，不能由记忆代替。
- References: [项目导航](../../../../PROJECTS.md) · [原观察日志](../../../../research/small-model-moe/main/explore/1212_representation_geometry/log.md) · E01 [Protocol](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E01_representation_geometry/protocol.md)、[Summary](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E01_representation_geometry/summary.md)、[Detailed](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E01_representation_geometry/detailed.md) 是观察与事后复核索引。E02 [Protocol](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/protocol.md)、[Summary](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/summary.md)、[Detailed](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/detailed.md) 保留事前规则、结论和可复核数据。

## 2026-12-13T11:59:43Z — 交付文件持久保存与注意力头设计练习

- Summary: 研究者希望学习怎样从功能相近提出可验证的替代假设。报告和 ZIP 交付遵循[项目保存规则](../../../../AGENTS.md#persistent-deliverables)，见[当日入口](../../../../daily_research_reports/1213/README_cn.md)。
- Current work: 临时下载目录已消失，按执行盘原文件重建实验包并校验。[设计练习](../../../../daily_research_reports/1213/2026-12-13_怎样检验两个注意力头能否互相替代.md)记录已测的比例移植和待讨论的关头对照。无新模型运行。
- Next action: 先听研究者给出四种开关组合的预测，再评估其对照、竞争解释和结论范围。不要把练习中的假设数字当成结果。
- Supersedes: 只更新本次讨论的优先问题。按句 V 回填和只保留少数头都没有执行。原始实验的结论与判据不变。
- References: [项目导航](../../../../PROJECTS.md) · [原干预记录](../../../../research/small-model-moe/main/explore/1213_qkv_interchange/log.md) · [续接页](continuation.md)。

## 2026-12-13T12:16:52Z — 区分换比例与关头，评估第一个实验预测

- Summary: 研究者预测 5 号关闭后，4 号开关两种情况的分差都很低。反馈见[当日设计练习](../../../../daily_research_reports/1213/2026-12-13_怎样检验两个注意力头能否互相替代.md)。按照研究者要求，先评估每一步是否服务历史细节保留，有机制遗漏时放慢，没有决策价值的细节及时收束。
- Current work: 核对实际替换操作、评价口径和假设示例。没有新运行或新的科学裁定。
- Next action: 先听研究者提出针对一般性损伤的对照，再评估其辨别力。暂不扩展为全模型剪枝。
- References: [问题 07](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [E02 实测](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/detailed.md) · [续接页](continuation.md)。
