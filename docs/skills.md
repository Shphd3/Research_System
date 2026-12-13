# Choose a project skill

Start with the [request in front of you](../AGENTS.md#read-the-skill-for-the-task). Open the matching skill before doing the work. Combine skills when the researcher asks for several things, such as explaining an experiment and drafting a meeting brief. Routine lookups, code edits and status checks can proceed directly. [Examples](research_skill_roles.html)

| Task | Skill |
|---|---|
| Refine a live question, predict a result or choose a distinguishing comparison | [research-progress-core](../.agents/skills/research-progress-core/SKILL.md) |
| Audit a specific inference, causal claim or competing explanation | [research-reasoning-auditor](../.agents/skills/research-reasoning-auditor/SKILL.md) |
| Compare outside theories, methods or papers | [scholar-mode](../.agents/skills/scholar-mode/SKILL.md) |
| Explain a named source, formula or result | [research-document-explainer](../.agents/skills/research-document-explainer/SKILL.md) |
| Draft or revise the question's Anchor | [problem-anchor-writer](../.agents/skills/problem-anchor-writer/SKILL.md) |
| Prepare or audit one formal experiment record | [experiment-card-writer](../.agents/skills/experiment-card-writer/SKILL.md) |
| Inspect or run an authorized remote experiment | [remote-experiment-workflow](../.agents/skills/remote-experiment-workflow/SKILL.md). For SCO devices, networking or storage, see [sco-control-training](../Projects/sco-control/skills/sco-control-training/SKILL.md). |
| Develop, review, draft or edit research text | [research-writing](../.agents/skills/research-writing/SKILL.md) handles reports, substantive explanations and focused prose edits. It uses short sentences and figures where useful. |
| Write a meeting brief, collaborator update or final report, or package a handoff | [research-communication](../.agents/skills/research-communication/SKILL.md) offers Meeting, Story, Final and Handoff. |
| Organize, archive or publish project records as requested | [research-mainline](../.agents/skills/research-mainline/SKILL.md) |
| Inspect or update the research graph | [research-graph-sop](../.agents/skills/research-graph-sop/SKILL.md) |
| Save or restore conversation progress | [research-memory](../.agents/skills/research-memory/SKILL.md) |

The source is `.agents/skills/`. The project's Claude entry points there. Check changes with `python tools/check_skills.py`. The [installer](../tools/install_skill_routes.py) updates host routes. Pass `--retire NAME` for each withdrawn route to back it up outside discovery.
