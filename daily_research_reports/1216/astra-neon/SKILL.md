---
name: astra-neon
description: 在 Codex 中把边界明确的编码任务交给 Antigravity CLI 的 Gemini 4 Neon，由 Astra 审查改动并独立验收。适用于用户指定 Neon 实现、补测试或局部重构。仅咨询、比较方案或查找 Skill 时不调用外部模型。
---

# Astra 定验收条件，Neon 写代码

主会话负责决策和验收。只委派一件可独立测试的事，不另开 Codex 中转会话。沿用用户指定的主模型和项目约束。研究任务由主会话锁定评估口径、分母、数据划分和预期结果。

## 派工前

1. 核对本次任务及允许发给 Google 的内容。沿用已有授权。运行 `agy models` 确认已登录且有 Neon。缺权限或模型时报告阻塞，不换模型。需要登录时由用户在终端完成 `agy login`。
2. 从当前文件版本创建独立临时副本。用 `job=$(mktemp -d)` 和 `mkdir "$job/work"`。只按原相对路径复制必要的普通文件，排除符号链接、凭据、原始数据、日志与检查点。保留初始版本用于比较。终端沙箱不保证所有文件访问都受限。
3. 在副本根目录写 `TASK.md`。给出目标、可读写文件、不可改的行为、一个输入输出例子和验收条件。要求只用内置文件工具编辑，禁止执行命令、联网、提交、转派或访问目录外文件。要求只回改动文件、未验证项和阻塞，限 150 字。保留一个独立反例给主会话。

## 在同一 Bash 会话中调用

默认用 Neon Medium。按用户选择调整档位。只交付简报和必要文件，不转发历史或工具流水。以下命令需要 Bash 和 jq。

```bash
(
  set -eu
  cd "${job:?}/work"
  agy --new-project --add-dir "$PWD" --sandbox --mode accept-edits \
    --model gemini-4-neon-medium --disable-slash-commands \
    --print-timeout 10m --output-format json \
    -p '用内置文件工具读取 TASK.md 并按要求编辑。不要运行命令或访问外部资源。' \
    >"$job/result.json" 2>"$job/stderr.log"
  if grep -Eiq 'denied|permission required|not permitted|not allowed|拒绝' "$job/stderr.log"; then
    echo '工具可能被拒绝，请检查 stderr.log 和实际改动' >&2
    exit 1
  fi
  jq -se 'if length == 1 and .[0].status == "SUCCESS"
     and ((.[0].denied_actions // []) | length == 0)
     and (.[0].response | type == "string" and test("[^[:space:]]"))
    then .[0] | {conversation_id, duration_seconds, usage, summary: .response[:400]}
    else error("检查 Neon 的状态、权限和结果") end' "$job/result.json"
)
```

## 验收

- 先查退出码及 stderr 的拒绝、超时或降级提示。即使退出码为 0，工具也可能被拒绝。受阻时检查残留改动，保留诊断，不扩大权限重试。
- 对照初始副本检查全部变化，含新文件和删除。拒绝越界改动及符号链接。确认原件未被并发改写，再按授权应用审核过的补丁。自行运行目标测试和保留反例。未经授权不提交、不启动训练。
- 只在具体测试失败且值得返工时，给同一任务补发一次最小失败样例。用该次 `--conversation <id>` 替换 `--new-project`，保留同一工作目录和独立回执。不要回传整份日志。
- 报告实际改动、测试与遗留问题。比较效率时按每个验收通过的任务记录双方各自用量、总耗时、返工轮数，计入失败成本。累计数字只取增量，取不到的标未知。
