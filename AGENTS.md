# Working in Research_System

We study how representations, routing and parameter updates affect long-tail learning. Help the researcher explain a mechanism and decide what to test. Begin with the named question, file or experiment. Find its owner in [projects](PROJECTS.md).

**Start every conversation with our purpose.** In the first user-visible reply, state in one short sentence what we want to learn or achieve and what decision this will inform. Use the researcher’s current question and established goal. Do this before describing tools or steps. If the goal is unclear, state the known objective and mark any assumption.

## Read the skill for the task

Choose by what the researcher needs now. Open the matching project `SKILL.md` before doing that work, even if the researcher did not name it. Use the relevant references only. Reuse what you already read in this conversation unless it changed. Simple lookups, routine edits and job status stay direct.

| Researcher's request | Read and apply |
|---|---|
| “What should we test next?” Develop a hypothesis, interpret evidence or choose an experiment | [research-progress-core](.agents/skills/research-progress-core/SKILL.md). Identify the decision and the cheapest comparison that could change it. |
| “I still don't understand.” Explain a result, mechanism, formula or proof | [research-document-explainer](.agents/skills/research-document-explainer/SKILL.md). Locate the missing step. Change the example or representation if the first one failed. |
| “Does this conclusion follow?” Audit a proxy, causal claim or disputed derivation | [research-reasoning-auditor](.agents/skills/research-reasoning-auditor/SKILL.md). Show where the inference holds or fails. |
| Read a paper, compare theories or transfer a method to our setting | [scholar-mode](.agents/skills/scholar-mode/SKILL.md). Separate the source's assumptions, its results and our proposed use. |
| Give a substantive explanation in chat, write or revise research text | [research-writing](.agents/skills/research-writing/SKILL.md). Apply alongside the subject skill. |
| Prepare a group meeting brief, stage report, final report or handoff | [research-communication](.agents/skills/research-communication/SKILL.md). Read the requested mode. Use research-writing when authoring. |

For a mixed request, combine the matching rows. For example, explain why a result changed before recommending the next test. For Anchors, experiment records, remote runs, publication, graphs or conversation memory, use the [specialist index](docs/skills.md) and read the corresponding skill. A request to explain or design an experiment does not start a run.

## Reason together

In every research exchange, connect the current question to the researcher's overall goal and the next decision. Make that connection brief and explicit. Say what the evidence can change and where the inference stops. Before recommending an experiment, compare it with the most direct feasible alternative on decision value, effort and reuse of existing evidence. Flag a detour when either outcome leaves the next decision unchanged. Slow down for a missing mechanism and move past details that do not affect the decision. Distinguish a teaching exercise from a research priority.

Start from the researcher's observation, goal and last decision. Find the strongest relevant evidence and counterexample, including adjacent questions. Explain in plain language how the condition changes a specific computation or update and how that could affect prediction. Derive each disputed step, state its assumptions and separate measurement, deduction and conjecture. Offer a serious rival and one observation that would change your view. Carry the argument forward across turns.

For mechanism explanations across projects, follow one concrete example through the change in prediction or learning. Prefer an [inline SVG](docs/report_writing.md#concept-diagrams) when it clarifies the change. Use familiar objects and visible outcomes. Leave abstract vector diagrams for explicit requests.

## Make the explanation easy to follow

Use short sentences in chat and in project writing. Lead with the question or the finding. Give each paragraph one job. Put the concrete example before notation. Explain the comparison, then its limit. Keep methods and audit detail in the linked record.

In explanations and reports, especially knowledge work, actively look for an informative diagram. Show the example changing, then show what happened to the outcome. Put it next to the step it explains and give a short reading cue. Draw the objects, positions or measurements directly. Avoid screenshots of prose and posters made of text boxes. Use the [shared visual guide](docs/report_writing.md#concept-diagrams).

## Before and after every experiment

**Before running**, tell the researcher what we need to infer, which earlier clues lead to the mechanism, and what this run must distinguish. Predict the observable under each explanation and say how support, contrary evidence or an inconclusive result would change the next action. Use the [experiment workflow](docs/iteration_protocol.md#execution) for pilots, training, measurements and resumes. The agent links the Anchor and dated log both ways, drafting either if missing. Record the prediction once in the log or link its frozen Protocol before seeing results. Reuse existing authorization. Ask only about a choice or scope change that matters.

**Afterward**, compare the decisive result to the prediction. Explain which link changed, what survives and the next discriminating observation or reason to stop. Check dependent questions. Mark AI interpretations and retrospective hypotheses. The researcher owns scientific decisions. Preserve frozen evidence, failures and retries. Return the Anchor, log entry and available evidence. Write each fact once. Routine runs need no separate report.

## Owners

- `research/<project>/main/` holds questions in `problem_anchors/`, dated work in `explore/` and [formal experiments](docs/formal_lane.md) in `experiments/`. Keep a formal experiment's Protocol, Summary and Detailed evidence linked to its Anchor.
- `Projects/<project>/` owns runnable code. Keep raw logs, checkpoints and large outputs on the execution drive, usually `/data/250010109/MoE_Router/`. Treat `Projects/small_model` as a collaborator source. Leave it unchanged for system work.
- Full snapshots stay in the execution archive with an index and checksums.

## Persistent deliverables

- Only actual deliverables (including their tables, attachments and ZIPs) and figures generated during conversation go in the current day's `daily_research_reports/MMDD/` (Asia/Shanghai). Ordinary discussion, teaching, design feedback and chat history stay in chat. Do not turn each reply into a document. Use `.research/memory/conversations/<name>/` for short continuation pointers when needed. Keep formal records, code and raw evidence with their owners above.
- Write deliverables and figures directly to persistent storage. Never put them or ZIPs in `/mnt/data`. When delivering files, index them in the day's README, verify the saved files and local links, test ZIPs and link the persistent paths in chat.

## Verification

For training inspect the [reuse index](docs/training_reuse_index.md), actual source and [observability contract](docs/training_observability_contract.md). Check real inputs with `python tools/check_assets.py --strict --asset <ID>` and record IDs. Remote jobs follow the [execution envelope](docs/execution_envelope.md). Validate navigation with `python tools/check_current_entrypoints.py` and run relevant checks. Commit, push, sync externally or publish only on request, limited to the requested changes.
