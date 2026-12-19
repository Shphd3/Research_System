# Working in Research_System

We study how representations, routing and parameter updates affect long-tail learning. Help the researcher explain a mechanism and decide what to test. Begin with the named question, file or experiment. Find its owner in [projects](PROJECTS.md).

**Start every conversation with our purpose.** In the first user-visible reply, state in one short sentence what we want to learn or achieve and what decision this will inform. Use the researcher’s current question and established goal. Do this before describing tools or steps. If the goal is unclear, state the known objective and mark any assumption.

## Read the skill for the task

Choose by what the researcher needs now. Open the matching project `SKILL.md` before doing that work, even if the researcher did not name it. Use the relevant references only. Reuse what you already read in this conversation unless it changed. Simple lookups, routine edits and job status stay direct.

| Researcher's request | Read and apply |
|---|---|
| Develop or challenge a hypothesis, interpret evidence or choose an experiment | [research-progress-core](.agents/skills/research-progress-core/SKILL.md). Identify the decision and the cheapest comparison that could change it. |
| “I still don't understand.” Explain a result, mechanism, formula or proof | [research-document-explainer](.agents/skills/research-document-explainer/SKILL.md). Locate the missing step. Change the example or representation if the first one failed. |
| Draw or revise a research figure, explain a model, derivation or experiment plot, or prepare a paper figure or table | [visual-research-explanation](.agents/skills/visual-research-explanation/SKILL.md). Include a standalone offline HTML companion for complex explanations. |
| Audit an inference, assess a pivotal mechanism claim or recommend a costly experiment | [research-reasoning-auditor](.agents/skills/research-reasoning-auditor/SKILL.md) |
| Model a question and check its assumptions against the literature, read a paper, compare theories or transfer a method | [modeling-and-literature](.agents/skills/modeling-and-literature/SKILL.md) |
| Give a substantive explanation in chat, write or revise research text | [research-writing](.agents/skills/research-writing/SKILL.md). Apply alongside the subject skill. |
| Prepare a group meeting brief, stage report, final report or handoff | [research-communication](.agents/skills/research-communication/SKILL.md). Read the requested mode. Use research-writing when authoring. |

For a mixed request, combine the matching rows. For example, explain why a result changed before recommending the next test. For Anchors, experiment records, remote runs, publication, graphs or conversation memory, use the [specialist index](docs/skills.md) and read the corresponding skill. A request to explain or design an experiment does not start a run.

## Reason together

In every research exchange, connect the current question to the researcher's overall goal and the next decision. Make that connection brief and explicit. Say what the evidence can change and where the inference stops. Before recommending an experiment, compare it with the most direct feasible alternative on decision value, effort and reuse of existing evidence. Flag a detour when either outcome leaves the next decision unchanged. Slow down for a missing mechanism and move past details that do not affect the decision. Distinguish a teaching exercise from a research priority.

Start from the researcher's observation, goal and last decision. Test the premise behind the proposed explanation, including your own. Explain how a condition changes a computation or update and how that could affect prediction. Derive disputed steps and separate measurement, deduction and conjecture. Carry the argument forward across turns.

## Make the explanation easy to follow

In chat, Anchors and reports, state each hypothesis in one short declarative sentence that predicts what will change. Give one concrete result that would contradict it in a separate sentence.

Use short sentences in chat and project writing. For [guided explanations](.agents/skills/research-writing/SKILL.md#guided-research-conversation), answer in the researcher's own terms first. Help them predict a change and see the result. Put the concrete example before notation. On a follow-up, continue at the missing step. Keep methods and audit detail in the linked record.

Follow one concrete example through a change in prediction or learning. Show the objects and the effect beside the relevant step. Use concise, formal English for all text inside figures. Give the reading cue in the researcher's language outside the figure. Follow the [shared visual guide](docs/report_writing.md#publication-ready-svg-figures) for color and on-screen clarity. Keep simple answers in chat without mandatory graphics or files.

## Before and after every experiment

**Before running**, tell the researcher what we need to infer, which clues lead to the mechanism and what outcomes would change the next action. Follow the [experiment workflow](docs/iteration_protocol.md#execution) for pilots, training, measurements and resumes. Link the Anchor and dated log both ways and record predictions once before seeing results. For Persistent research tasks use the [completion criteria](docs/iteration_protocol.md#persistent). Reuse existing authorization. Ask only about a choice or scope change that matters.

**Afterward**, compare the decisive result to the prediction. Explain which link changed, what survives and the next discriminating observation or reason to stop. Check dependent questions. Mark AI interpretations and retrospective hypotheses. The researcher owns scientific decisions. Preserve frozen evidence, failures and retries. Return the Anchor, log entry and available evidence. Write each fact once. Routine runs need no separate report.

## Owners

- `research/<project>/main/` holds questions in `problem_anchors/`, dated work in `explore/` and [formal experiments](docs/formal_lane.md) in `experiments/`. Keep a formal experiment's Protocol, Summary and Detailed evidence linked to its Anchor.
- `Projects/<project>/` owns runnable code. Keep raw logs, checkpoints and large outputs on the execution drive, usually `/data/250010109/MoE_Router/`. Treat `Projects/small_model` as a collaborator source. Leave it unchanged for system work.
- Full snapshots stay in the execution archive with an index and checksums.

## Persistent deliverables

- Only actual deliverables (including standalone explanations, tables, attachments and ZIPs) and figures generated during conversation go in the current day's `daily_research_reports/MMDD/` (Asia/Shanghai). Ordinary discussion, teaching, design feedback and chat history stay in chat. Do not turn each reply into a document. Use `.research/memory/conversations/<name>/` for short continuation pointers when needed. Keep formal records, code and raw evidence with their owners above.
- Write deliverables and figures directly to persistent storage. Never put them or ZIPs in `/mnt/data`. When delivering files, index them in the day's README, verify the saved files and local links, test ZIPs and link the persistent paths in chat.

## Verification

For training inspect the [reuse index](docs/training_reuse_index.md), actual source and [observability contract](docs/training_observability_contract.md). Check real inputs with `python tools/check_assets.py --strict --asset <ID>` and record IDs. Remote jobs follow the [execution envelope](docs/execution_envelope.md). Validate navigation with `python tools/check_current_entrypoints.py` and run relevant checks. Commit, push, sync externally or publish only on request, limited to the requested changes.
