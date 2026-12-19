# Writing research reports

Give the answer early. Show the reasoning and comparison that support it. Explain what decision it changes when relevant. Use the shared standard for interviewing, reviewing, drafting and rewriting. [Research writing](../.agents/skills/research-writing/SKILL.md) · [中文入口](report_writing_cn.md)

## Where the report goes

Only actual deliverables with their companion files and figures generated in conversation go in today's [daily reports](../daily_research_reports/README_cn.md). Keep ordinary discussion, explanations and design feedback in chat. Follow the [project storage rule](../AGENTS.md#persistent-deliverables) for ZIPs, links and handoffs. The table below identifies the owner of the research record.

| Reader's need | Where to write |
|---|---|
| An update for the next group meeting | The dated [meeting brief](../.agents/skills/research-communication/references/meeting.md). Lead with what the group learned and one decisive comparison. |
| A collaborator catching up on a research line | A [stage report](../.agents/skills/research-communication/references/story.md) that follows the question from its origins to the next decision. For Xingyu's small-model work, the README indexes dated, topic-named reports under `report/`. |
| A settled answer to a bounded question | A [final report](../.agents/skills/research-communication/references/final_report.md) beside the owning Anchor. Preserve the researcher's judgment and its scope. |
| The result of one named experiment | The [Summary](../templates/research_process/experiment_summary_template.md) answers the question. Detailed explains the actual procedure, deviations and evidence. [Formal records](formal_lane.md) |

## Objects, operations and first-use terms

Explain an unfamiliar object where a reader needs it. For instance, selecting one frozen parameter update for every example tests a fixed choice. Training an expert changes its weights. When the distinction affects the claim, identify exactly what was selected, fitted or frozen. [Project terminology](research_terminology.md)

## Reading sequence for chat and knowledge work

Start with a short answer. Follow one example through the comparison. Give the reader a diagram at the step where the mechanism becomes hard to picture. Put the measured result and its limits next. Keep extended setup, estimates and failure checks in their owning documents. This order works in chat, a report, an Anchor or a Protocol. Retain required section headings for formal records.

## Why a comparison is performed

Connect the original uncertainty to what the experiment changes and holds fixed. Give the baseline, decisive values, unit, population or denominator, and uncertainty where it affects the choice. Explain how the result bears on the strongest competing explanation. Preserve adverse results and the difference between a measured effect and a proposed explanation. A fact-first review follows the reader's request. [Review modes](research_analysis_review_contract.md#review-mode)

## Formula meaning and evidence scope

Define the quantity, units, averaging population and assumptions near the equation. State whether a relation is exact, approximate or conjectured. For example, variation between true group means and uncertainty in an estimated mean describe different sources of variation. Say which one a proposed operation removes. [Math notation](markdown_math.md)

A frozen readout measures accessible information. A functional intervention measures the effect of changing the model at a given checkpoint. A claim about learning speed needs training evidence at matched quality. An accessible source link can help a reader follow the derivation.

## Publication-ready SVG figures

Use a figure when the reader needs to see a relationship, follow a mechanism or compare results. A sentence or a table can convey a simple comparison. Design for the screen by default. Reserve PDF export, column widths and print proofs for explicit requests.

- **Write every figure in concise, formal English.** This includes the title, axes, units, legend, module names, annotations, callouts and every interactive state. Preserve exact identifiers, symbols and values. Put the reading cue and longer explanation outside the figure in the reader's language.
- **Lead the eye to one comparison.** Align shared scales and make the baseline visible. Use a light canvas, dark ink (`#14283F`), slate references (`#4C6076`), cobalt (`#3657B5`) for the main quantity and teal (`#00796F`) for a second quantity. Use warm accents sparingly for exceptions. Adapt the palette when color encodes the data. Keep each color's meaning stable and repeat it with labels, markers or line styles.
- **Check at the displayed size.** Use consistent type, clear contrast and enough space between groups. Label axes and units. Show the matched conditions, normalization, denominators and uncertainty where they affect the comparison.
- **Keep the source and caption with the figure.** Name the comparison, explain how to read it and say whether it depicts a mathematical illustration, synthetic simulation or measured result. Link schematics to the relevant equations and assumptions. Link result plots to their data and plotting code in the owning experiment record.
- **Deliver and inspect the SVG.** Save a standalone SVG with a `viewBox` and vector labels and geometry. Keep it with the report and embed it near the relevant passage with a relative path and descriptive alt text. Render the report and the standalone figure at the intended size. Check glyphs, clipping, alignment, contrast, links and agreement with the source values.

### Concept diagrams

Use [visual-research-explanation](../.agents/skills/visual-research-explanation/SKILL.md) for model diagrams, worked derivations and measured plots. A complex explanation includes a standalone HTML companion. Embed each figure so the page works by itself. Keep the matching standalone SVG available for reuse.

In research conversations and reports, follow one concrete example. Name the input, the one thing that changes and the prediction or learning outcome. When it helps, show an SVG beside that step, with an inline preview and a short reading cue. Reuse a supplied figure when it fits. Identify a reconstruction and its source if the original is unavailable.

Choose familiar objects and make the effect visible. For instance, keep a question fixed, exchange two teams' venues and align the two answer probabilities on one scale. For learning over time, show when a skill first meets the threshold and how long it stays there. Prefer paired scenes, timelines, counts and measured curves. Keep prose outside the drawing. Leave vector arrows and abstract projection diagrams for explicit requests. Essential equations and quantitative evidence still belong in the explanation.

Use consistent labels for fixed and changing quantities. Mark an illustrative calculation, a synthetic result or a real measurement near the figure. Verify the rendered comparison at reading size. Use a sentence or small table when it is clearer. There is no figure quota.

For a knowledge-work report or a longer chat explanation, actively design a diagram for the decision. For instance, draw two colored lockers, move the camera between them and align the changes in the predicted color on one scale. A browser view can let the reader switch the condition while keeping the question fixed. Provide a readable static view too. Hide the paragraphs during review. The geometry or the depicted action should still carry a meaningful comparison. A screenshot of the paragraph adds no evidence.

## Check the text itself

Write for a reader who has only the report. Put the deciding comparison in the body with its baseline, values and units. Keep each sentence to one main point and make the link between observations and conclusions explicit. Put supporting measurements at the end when they change how to read the result. Keep full tables and run history with the experiment. [Shared sentence guidance](../.agents/skills/research-writing/SKILL.md#clear-sentences)

These illustrative examples show how a comparison changes the wording.

| Evidence | Wording the evidence supports |
|---|---|
| An illustrative loss falls from 1.0 to 0.9 with auxiliary supervision and to 0.8 without it, from the same model state. | Both settings improve. Auxiliary supervision reduces the improvement by 0.1 on this batch. |
| Concentration and failure occur in the same examples. | They co-occur. Changing concentration while controlling for scale and training history would test its contribution. |
| A routing change exceeds the predeclared loss limit at the moment of switching. | Report the measured cost and where the run stopped. Later training performance remains open. |

Use the [Anchor and dated log](iteration_protocol.md#execution) to recover the actual inputs, run, result and decision.

Background on clear technical prose includes [Karpathy's writing note](https://x.com/karpathy/status/2105819303471976479) and the [STE maintenance group's FAQ](https://asd-ste100.org/STE_faq.html).

## Small-model stage reports

Use a formal research title and keep the report date in the filename and index. Organize the argument around the research question, the comparisons that changed the answer, and the next decision. Give the decisive values, baselines and units in the body so a collaborator can assess each claim from the report alone. Reserve the appendix for supporting data that affect interpretation. Close with what the existing model can test and what result would justify changing the architecture or expanding training. [Example on mid-layer attention and sample efficiency](https://github.com/memxlife/small_model/blob/3de7dc8b176a10087cf76f511f389a5999dddeab/users/XingyuDeng/report/2026-12-02_长程推理中的中层注意力分工.md)
