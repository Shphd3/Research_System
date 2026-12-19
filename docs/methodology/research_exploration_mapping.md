# Research Exploration Coverage

Source: `memxlife/research-exploration-skill` at
`0963fe5d683c8a1e6c394b718492f46bee22d5c1`; source prefix
`.codex/skills/research-exploration/`. Base integration audited against
Research_System `8e7528564a94b21125d15c9b7e819363ff4ef4dc`.
The pinned entry and eleven methodology references were inspected. The
attachment's prior claim of having inspected a ZIP is not used as proof of
local ZIP access. Attribution: [license](../../THIRD_PARTY_NOTICES.md).

“Retained” means an existing local contract already carries the obligation;
“extended” means its task route or substantive check was added here. Neither
means model behavior or scientific validity has been empirically established.
R-codes identify [review scenarios](research_exploration_regression_cases.md),
not successful external-model runs.

| Obligation / upstream source | Local owner and contract | Treatment | Scenario |
|---|---|---|---|
| Stage selection and no routine-work ceremony / SKILL.md | [Kernel](research_exploration_kernel.md), task entrypoints | Extended, no new root skill | R16 |
| Importance and problem structure / problem_discovery.md | [Progress discovery](../../.agents/skills/research-progress-core/references/problem_discovery.md) | Extended | R01, R08 |
| Falsifiable external priors / research_documentation.md | Anchor section 2; [kernel 1](research_exploration_kernel.md#1-question-and-structure) | Retained and clarified | R08, R17 |
| Variables, exact objective, constraints, information / research_documentation.md | [Anchor entry](../../.agents/skills/problem-anchor-writer/SKILL.md), section 4 | Extended | R03, R17 |
| Learned variables, shortcuts, supervision / learnable_model_completion.md | [Learnable design](../../.agents/skills/problem-anchor-writer/references/learnable_research_design.md) | Retained and compressed | R09, R17 |
| Input-to-output prior-art explanation and hidden teacher / literature_prior_art_evidence.md | [Prior-art contract](../../.agents/skills/problem-anchor-writer/references/prior_art_mechanism_decision.md), [modeling-and-literature](../../.agents/skills/modeling-and-literature/SKILL.md) → Anchor §5 | Extended | R09, R18 |
| Prior -> math -> computation -> why -> limitation / research_documentation.md | Kernel 3; Anchor 5 Goal/How/Why | Retained with explicit route | R03, R18 |
| Freeze outcome-changing choices and stage handoffs / algorithm_specification.md | Experiment entry and existing Protocol A-G/freeze contracts | Retained | R06, R11 |
| Known-good/bad/confusing micro-test / profiling_and_evidence.md | [Progress profiling](../../.agents/skills/research-progress-core/references/profiling_and_evidence.md) | Retained | R11 |
| Operational/train/dev/confirmation isolation / learnable_model_completion.md, algorithm_specification.md | Learned design and existing Protocol/evidence contracts | Retained | R09 |
| Stage artifacts, error structure, temporal evidence / profiling_and_evidence.md | Progress profiling, existing Detailed/lineage contracts | Retained | R11, R14 |
| Measurement vs implementation/model/prior/question failure / failure_decomposition.md | [Result interpretation](../../.agents/skills/research-progress-core/references/result_interpretation.md), existing failure reference | Extended | R11 |
| Downstream goal and unequal error-cost audit / goal_audit.md | Existing progress goal audit; kernel 5 | Retained | R01 |
| Typed question relations, coupled evidence and activation / problem_refinement.md | [Question refinement](../../.agents/skills/research-progress-core/references/question_refinement.md), existing Anchor hierarchy | Extended, local paths retained | R05, R10 |
| Evidence propagation and closure compaction / problem_refinement.md, research_documentation.md | Progress refinement, Anchor 7-8, Detailed, final report | Extended; one history | R10, R11 |
| Plot contract and bounded rendering audit / research_viewer_design.md | [Visual contract](../../.agents/skills/experiment-card-writer/references/visual_evidence_contract.md), [visual explanations](../../.agents/skills/visual-research-explanation/SKILL.md) | Static evidence with offline HTML for complex explanations | R12, R45, R46 |
| First-reader clarity / research_documentation.md, research_loop_checklist.md | Existing Anchor checks and the Meeting, Story and Final modes of [research-communication](../../.agents/skills/research-communication/SKILL.md) | Extended to first drafts and revisions | R04, R07 |
| Stage-aware audit and forward fixtures / research_loop_checklist.md | [Regression scenarios](research_exploration_regression_cases.md), applicable owner checks | Adapted without duplicate full checklist | R01-R21 |
| Math-source vs rendering / scripts/check_markdown_math.py | [Local source checker](../../tools/check_markdown_math.py), existing math convention | Adapted, scoped checker not renderer | R12, R16 |
| Stable bounded final synthesis / SKILL.md stable-conclusion stage and upstream `research-final-report/SKILL.md` | [Final mode of research-communication](../../.agents/skills/research-communication/references/final_report.md) | Flexible headings and researcher-confirmed finality | R05, R07 |
| Existing-proof search and absence limits / local 0928 audit correction | [Mechanism closure](../../.agents/skills/research-reasoning-auditor/references/mathematical_mechanism_closure.md) | New local safeguard | R04, R13 |
| Factor identification and local-to-decision bridge / local correction | Mechanism closure; experiment entry | New conditional safeguard | R05, R06, R14, R15 |
| Claim-appropriate evidence, justified dependencies and decision branches / local generalization | Kernel 1/5, progress refinement/interpretation, Anchor contract | Domain-independent adaptation | R19-R21 |

## Intentional Non-Imports

Upstream subsection-order failures and the former local zero-net-growth gate
are not adopted as scientific criteria. Preserve purpose-to-evidence logic and
content ownership, allow necessary modest growth and layered detail, and use the
[shared positive/negative examples and acceptance checks](../report_writing.md#check-the-text-itself).
The upstream source remains unchanged; this is an explicit local adaptation.

Upstream four/five-section `design.md` and automatic research map are replaced by
local eight-section Anchor and typed existing relationships. Full round history
stays in Detailed. The exploration log and Anchor section 8 retain the
researcher’s question-level judgment.

LaTeX build/toolchain, installer, viewer-server script and optional dashboard
infrastructure are not imported: they are peripheral tooling, not missing research
methodology. Paper writing follows the requested format; research delivery uses
self-contained Markdown with optional static figures. No automatic service, extra
model invocation, external repository edit or historical result
migration is authorized by this integration.

## Compression Basis And Limits

Follow the [Astra refactor](../archive/process_records/research_system_astra_review_20260926_cn.md) and
[Astra/Sol compatibility record](../archive/process_records/ai_workflow_compatibility_20260926_cn.md):
one source per rule, task-conditioned references, same authority across models,
no duplicate approval, factual completion with unknown judgment, and separate
entrypoint byte counts from actual read-path cost. Those records are historical
evidence, not a new Astra/Sol test performed in this refactor.
