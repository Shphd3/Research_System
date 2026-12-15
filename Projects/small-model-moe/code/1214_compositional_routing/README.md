# 从已有单项能力到低频组合题

[问题 11](../../../../research/small-model-moe/main/problem_anchors/11_compositional_routing/anchor_cn.md) · [审核方案](../../../../research/small-model-moe/main/experiments/11_compositional_routing/E01_roster_routing/protocol.md) · [生成记录](../../../../research/small-model-moe/main/explore/1214_compositional_routing/log.md) · [交互名册](../../../../daily_research_reports/1214/compositional-routing/index.html)

做一道题时，先找出哪两个条件有效。再问所选的专家是否能找对人。第一张表把“姓张”与“东区”对调，正确行从 10 变成 12。换分发方式，标准答案始终不变。

## 复核审核样例

从仓库根目录运行。使用 Python 3.10 或更高版本。最后一项接口检查依赖 PyTorch。全程不拟合模型，不写正式数据。

```bash
src=Projects/small-model-moe/code/1214_compositional_routing
out=daily_research_reports/1214/compositional-routing
python -B "$src/verify.py" --out "$out"
python -B "$src/batches.py"
python -B "$src/check_contract.py"
```

若需重新生成，以下步骤在新的临时目录重建后做逐字节对比。已审的展示文件保持原样。

```bash
scratch=$(mktemp -d)
python -B "$src/roster.py" --out "$scratch"
python -B "$src/verify.py" --out "$scratch"
python -B "$src/preview.py" --out "$scratch"
for item in questions.jsonl audit.jsonl roster.svg index.html; do
    cmp "$scratch/$item" "$out/$item" || exit 1
done
```

## 数据与计算边界

| 入口 | 能检查什么 |
|---|---|
| [roster.py](roster.py) | 打乱 16 行、分配四个条件值、生成 4 道单项和 6 道组合题。每张表把六对随机路线不放回分给六道题。抽到正确路线也保留 |
| [verify.py](verify.py) | 用题面语法独立解析条件。复算标准答案，检查同表六个交集、换问法、行序、泄漏和分组。规则解析不进入模型 |
| [batches.py](batches.py) | 单项预热、混合批、只练姓氏职业。调度端拆出题面、可见分发信息和损失标签 |
| [routing.py](routing.py) | 调用四种策略。每个专家只接收问题字符和每行四个词面命中信号。学习门控只接收问题。前向等权，反向用入选对的 softmax 近似 |
| [check_contract.py](check_contract.py) | 仅用无语义占位符检查形状、输入边界、共同起点、归一化、行序和填充。无梯度、无优化器 |
| [preview.py](preview.py) 与 [网页模板](viewer.in) | 生成离线网页和示意图。为了人工审核，网页包含真值，绝不可用作训练输入 |

[题面](../../../../daily_research_reports/1214/compositional-routing/questions.jsonl)和[审核键](../../../../daily_research_reports/1214/compositional-routing/audit.jsonl)逐行对应。题面仅含 `question` 和 `rows`，两份文件均是审核样例。审核键含题目键、表号、变体、理想与随机调用、标准答案。四项从 0 到 3 依次表示姓氏、职业、工作区、班次。答案行号从 1 开始。单项统一走指定专家。题目键跨改写和重排保持不变。

目前仅有构造、前向和接口自检。训练、断点恢复、正式评估与作业提交均未执行。
