---
name: research-writing
description: "Guide research explanations in chat, including follow-ups on formulas and symbols. Draft, review or revise research reports with clear prose, useful figures and explicit evidence and uncertainty."
---

# Research writing

Apply this standard to researcher-authored and AI-generated research text. The researcher owns the scientific judgment. Help the author articulate it and give readers enough evidence to assess it. [Writing guide](../../../docs/report_writing.md)

## Useful, clear and the author's own

- **Useful.** Identify the intended reader, what they already know, the question the report answers and what the reader needs to understand or decide. Keep the decisive evidence in the body.
- **Clear.** Give the main answer early. Give each paragraph one purpose. Make the link between claims explicit. Default to natural Chinese and follow the requested audience and language.
- **The author's own.** Preserve the author's question, original observations, reasoning, judgment and material uncertainty. Identify gaps in intent or evidence. Ask a focused question when the answer would change the scientific argument. Attribute AI-generated interpretations and proposals.

## Clear sentences

- Prefer short, direct sentences. Give each sentence one main point. Put the concrete subject and action early. Explain an unfamiliar object or operation where the reader first needs it.
- Split sentences that stack conditions, steps, results and interpretations. Put the statements in the order the reader needs them. Say how one supports the next when the link matters.
- Keep the assumptions, units, denominators and uncertainty that affect a claim. State them close to the claim. Cut repeated caveats and wording that serves only to anticipate a hypothetical objection. Use the pinned examples for specific wording problems. [中文示例](references/prose-editing/upstream.md#示例) · [English examples](references/prose-editing/upstream.md#examples)

### Guided research conversation

In chat and explanatory pages, use the guided style the researcher calls “6.2 Sol 网页版”. Open with one sentence answering the current question in the reader’s terms. Develop one key idea at a time.

- On follow-up, resume at the line or symbol the reader reached. Assume nothing later has been read. If they are stuck, change the example or view.
- Keep notation stable. Name each new symbol’s role where it first matters. When a familiar symbol needs a reminder, add a short inline cue such as “Q（查询向量）”. Skip unrelated symbols and full recaps.
- Follow one example. Change one condition, let the reader predict the effect, then show it in the same answer unless they requested turn-by-turn teaching. Slow down where intuition breaks.
- Use one reading column. Put each equation, figure or comparison beside the change it explains. Link to audit details. Avoid stacked cards and repeated summaries.

For instance, when a reader asks why the largest weight can lose, try “**排第一只说明它比每个对手都重。** 想象左盘放一枚 3 克的砝码，右盘每次加一枚 1 克的砝码。加到第四枚，右盘就沉下去了。回到注意力，假设各处的值在答案方向上大小相同，目标为正，其余为负。这时就能像称砝码一样比较两边。” Check whether the real values meet those assumptions before drawing a mechanism conclusion.

## Choose the requested writing mode

| Mode | What to do |
|---|---|
| Interview | Identify the missing part of the argument. Ask the smallest question that would resolve it. Help the author articulate what they observed, what they suspect and what they can conclude. Confirm material scientific choices with the author. |
| Review | Start with purpose, logic and evidential support, then address organization and phrasing. Give concrete feedback at the relevant passage and explain its effect on the reader or claim. Present possible changes as suggestions. |
| Draft | Use the author's question, judgment and sources to build a self-contained argument. Show the decisive comparison or derivation under its actual conditions. Mark any unresolved judgment and draft the parts the sources support. |
| Rewrite | Edit the passage in place for a local wording request. For a broader rewrite, fix the argument and its order first. Then revise paragraphs and sentences. Retain technical meaning, values, assumptions and evidence status. Point out substantive discrepancies and give the basis for any scientific correction. |

Use the matching mode at the scale the user requested. Short factual answers can use the relevant clarity principles directly.

## Make the reasoning checkable

- In a theory report, introduce the object with a worked example, state the assumptions and explain the deciding mathematical relation. Include the derivation needed to assess the result and say where it applies.
- In an empirical report, put the baseline, what varied, what stayed fixed and the decisive values beside the claim. Give units, sample counts or denominators and uncertainty where they affect interpretation.
- When a proxy defines the groups, name what was counted in the first comparison. Keep that distinction in the takeaway. For example, Wikipedia page views measure popularity. A claim about exposure to a fact during training needs separate evidence.
- Use the original records to verify statements, numbers and citations. State the basis of each material claim in context, such as a mathematical assumption, a deduction, a synthetic simulation, a measured result or an interpretation. Describe proposed tests as proposals and leave missing evidence visible.

## Explain concepts with figures

Use a figure when it helps the reader see a relationship, follow a mechanism or compare conditions. Use a sentence or table when it gives the answer clearly.

For a mechanism, follow one concrete example from input through the changed operation to its observable effect. Prefer an inline SVG with aligned alternatives, a sequence of events or a simple plot. Let position, length or marks carry the comparison. Keep labels short and put the reasoning in the surrounding text. Avoid abstract vector diagrams unless requested. [Concept diagrams](../../../docs/report_writing.md#concept-diagrams)

Show a readable preview next to the explanation in conversation when available. If changing an input helps answer the question, use an interactive view where supported. Keep all figure text in formal English and inspect the result at its on-screen reading size. For a report figure, deliver a standalone SVG with a relative link, caption and source. [Shared figure standard](../../../docs/report_writing.md#publication-ready-svg-figures)

### Design a visual explanation

When the task calls for a complex architecture diagram, a worked visual derivation or a measured plot, use [visual-research-explanation](../visual-research-explanation/SKILL.md). Check what the geometry teaches after hiding the prose. Keep a static reading path in interactive reports.

## Review the delivery

Read the report as a reader with only the document. Check that each important sentence can be understood on first reading. Confirm the question, reasoning and evidence are visible. Verify definitions, assumptions and numbers against their sources. Check the captions, links and rendering of any figures. Preserve the author's judgment and genuine uncertainty.

Use the artifact owner's workflow for the requested report or canonical record. Use the reasoning audit workflow for disputed scientific inferences. [Research communication](../research-communication/SKILL.md) · [Experiment reports](../experiment-card-writer/SKILL.md) · [Research reasoning audit](../research-reasoning-auditor/SKILL.md)
