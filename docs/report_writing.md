# Self-contained research writing

[中文](report_writing_cn.md)

Help the reader understand the question, reasoning, evidence and scope on first reading. Apply the shared writing standard to reports and research explanations. Use the requested interview, review, draft or rewrite mode. [Research writing](../.agents/skills/research-writing/SKILL.md)

## Language

- Prefer short sentences with a concrete subject and action. Give each sentence one main point. Split a long sentence when it combines conditions, results and interpretation. Keep essential conditions close to the claim. [Shared sentence guidance](../.agents/skills/research-writing/SKILL.md#clear-sentences)
- Use one consistent term for each object. Define necessary technical terms and
  symbols where they first matter. Do not vary synonyms for stylistic effect.
- Put the main answer early. Each paragraph develops one point; a link supplies
  evidence rather than substituting for the explanation.
- Keep assumptions, quantifiers, uncertainty and scope. Simpler wording must not
  turn a local observation into a general claim, a hypothesis into a result, or
  a mathematical relation into a causal finding.
- Write natural Chinese and clear English. Do not enforce English word counts
  on Chinese, impose a controlled dictionary on scientific notation, or claim
  ASD-STE100 compliance without a separate compliance check.

## Objects, operations and first-use terms

Before naming a technical term, explain **what object it refers to, how it is
obtained, how it is used, and which question it answers**. A translation or another
abstract noun is not a definition. Put this explanation in the body at first use;
a glossary may help retrieval but cannot carry the argument alone.

Separate construction, selection and learning status. For example, averaging raw
domain gradients constructs a **common update**; selecting one update on fitting
data and using it everywhere is **fixed selection**; keeping all candidate updates
unchanged throughout evaluation defines a **frozen candidate library**. Neither
selection rule is a trained expert. Distinguish a parameter increment, its induced
activation displacement, an expert with learned weights and a shared module whose
weights continue to train. Reconstruct these operations from the owning Protocol
and implementation; do not transfer a step size or interface between experiments.

## Why a comparison is performed

For each experiment, make the following logical links readable within its
existing structure. Adapt the reading order to the reader's dependencies:

1. The concrete uncertainty and its relation to the root question.
2. The prior judgment or candidate hypothesis and a credible competing explanation.
3. What changes, what stays fixed and what is compared.
4. What each control rules out, and what it leaves unresolved.
5. Which outcomes would change the judgment, including non-support and insufficiency.
6. The observed outcome, supported claim, remaining boundary and resulting decision
   or explicitly labeled AI suggestion.

“Further analysis” or “validate effectiveness” is not a purpose. A proved identity
does not need an invented empirical rival. Summary's content roles and Anchor's
eight content owners aid retrieval; template order is not scientific evidence.

## Formula meaning and evidence scope

Near each equation, define the objects/symbols, dimensions or units, random variables,
expectation or averaging domain, necessary assumptions and intended use. State whether
the quantity is empirical training loss, heldout loss or population risk; total risk
or excess risk after subtracting irreducible randomness; squared or half-squared
loss; and an exact relation, local approximation or conjecture. Disambiguate symbols
reused by different models with a local correspondence, or rename in maintained
exposition without changing frozen evidence. A variance of group mean gradients is
not an estimator-noise covariance.

Name the random object behind “noise”: conditional variation of the true target
given the observed input, finite-sample error of an estimated mean, or minibatch
gradient fluctuation at a stated model state. “Denoising” requires an operation and
conditions; it does not mean deleting real group differences or correcting labels.

Distinguish model derivations, teaching examples, language-model measurements,
interpretations and unfinished work. One-step selection on a frozen model does not
establish continuing expert training. Winning a usage-matched random control does
not establish a win over a strong fixed baseline. An interval crossing zero does
not prove no effect. A failed implementation or unrun comparison is not an
architecture result. Keep values, uncertainty, versions and evidence identities.
Do not rewrite raw data, logs, receipts or frozen protocols as new history; clarify
their historical scope in the current report. Personal anxiety and assessments of
an advisor do not belong in research reports.

Each substantive section starts with the question it resolves and ends with the
judgment it changes and the uncertainty it leaves. Remove repeated exposition that
does not help understanding. These are meaning requirements, not mandatory repeated
labels or a requirement to lengthen every section.

## Content and depth

### Purpose, Model, Hypothesis, Conclusion, Analysis

For new or revised summaries and research analyses, cover the following content.
The numbered order is a useful example, not a mandatory sequence or set of headings:

1. **Purpose:** which uncertainty matters, how it relates to the root question,
   and what understanding an answer changes.
2. **Model:** define the actual system, data/task, trainable and frozen objects,
   update or intervention, and measured quantities. Explain necessary mathematical
   relations and their assumptions before using them. Distinguish the implemented
   system from a proposed explanatory model; mark exact, approximate and untested
   relations. Do not invent a model to fill the section.
3. **Hypothesis:** state falsifiable expectations, the strongest credible rival,
   and the comparison that distinguishes them. Keep the original population,
   conditions and time horizon; identify post-hoc interpretations explicitly.
4. **Conclusion:** answer the Purpose with the smallest decisive values and their
   scope. State what is supported, weakened or unresolved. Keep absent researcher
   judgment Unknown; exposition does not confer scientific approval.
5. **Analysis:** explain how the conclusion follows. Separate observations from
   interpretation; state baselines, changed/held-fixed quantities, actual steps,
   metric/unit, aggregation, uncertainty, controls and remaining rivals. Connect
   derivations to measurements. Report material residuals, approximation error
   and numerical error separately. An identity check is not mechanism evidence.

Usually give a bounded answer before detailed analysis so readers know what the
evidence supports. Reorder or combine sections when this improves understanding;
do not choose an answer before inspecting evidence. Use the
[English template](../templates/research_process/experiment_summary_template.md)
and [Chinese companion](../templates/research_process/experiment_summary_template_cn.md)
when writing a full Summary.

Use this logic in replies too, at the depth needed for the question. A short
reply gives the answer, decisive reason and boundary; a complex reply retains the
necessary model, derivation and evidence. Do not expand every reply into a report.

These are coverage checks for full Summaries and requested analyses, not fixed
headings, word limits or a no-growth rule. Allow modest growth for a missing
definition, logical bridge or material limitation; remove redundant prose instead
of compressing words together. Put full derivations, sensitivity tables and audit
evidence in their owning appendix or Detailed record. The body retains enough
reasoning and decisive evidence to assess its answer. Reuse existing derivations;
theory uses proof/counterexamples and observations must not
invent a mechanism. Put the meeting's speaking core first and detail/Q&A later.
A long requested report starts with a brief route through its sections.

Use headings suited to the research. Formal arguments, observational studies,
interventions and engineering comparisons need different evidence; none requires
an invented experiment or model to fill a template. The existing eight-section
Anchor keeps its eight content owners; Summary covers the roles above in a
reader-driven order. Subsection order alone cannot fail an otherwise sound argument.
Detailed retains its evidence-ledger structure. This format update does not
rewrite historical records or frozen Protocols; a requested revision preserves
their values, evidence identities and claim boundaries. Full reports use the
advisor research-exploration method already integrated in the
[final-report skill](../.agents/skills/research-final-report/SKILL.md): explain
priors, model, computation, checks and what was learned to a reader who knows
basic mathematics and ML but has not seen the conversation.

## Results analysis and scientific conclusion

Results analysis explains measurements, comparisons, uncertainty, validity and
alternative explanations. A scientific conclusion answers the original purpose
and states the resulting change in understanding. Cite the smallest decisive
evidence; do not substitute a metric list or a pass/fail label for that answer.
Detailed analyses remain in Detailed, with only the necessary support in Summary.
If the evidence changes no scientific judgment yet, name the unresolved issue.
Do not create a deeper mechanism or broaden the question to make a conclusion
sound meaningful. Missing researcher judgment stays Unknown; AI interpretations
and next-step suggestions remain labeled proposals.

## Complete Markdown delivery

Use self-contained Markdown/text as the durable research record. When the
researcher requests a visual map or interactive view, provide it as a derived
reading surface linked to those records. Static figures may supplement
the text, but the question, decisive findings, reasoning and boundary must remain
understandable without opening an image, clicking a link or expanding hidden content.

- **Reading order:** give the question, bounded answer and evidence status early.
  Then explain the objects, reasoning/comparison and decisive evidence in dependency
  order. Put optional derivations and audit detail later under descriptive headings.
  A long document may start with a short reading route naming its sections/files;
  short replies need no contents table or fixed section count.
- **Formulas:** name the quantity and purpose before the equation; define symbols,
  types/units and conditions at first use. Explain the operation and implication in
  words, keeping exact relations, approximations and hypotheses distinct. Use the
  existing [math syntax](markdown_math.md); the explanation must still make sense
  when a reader sees literal TeX rather than rendered notation.
- **Numbers and comparisons:** state the compared objects, baseline, metric/unit,
  sample or aggregation basis, decisive value and uncertainty or its absence.
  Use a compact table when it makes comparison easier, and state the takeaway in
  prose. Avoid wide tables when a short list is clearer.
- **Figures:** explain the conditions, visible result and limits in the text. Choose a figure when seeing the relationship or comparison helps the reader. [Report figure guidance](#publication-ready-svg-figures)
- **Evidence and navigation:** put a descriptive source link near each decisive
  claim. Include enough setup and explanation to assess the claim without opening
  it; complete logs, settings and lineage stay with their owner. At a reading entry,
  give the project-relative file path as well as its role so a reader can locate it
  even when links do not open. State missing sources and unknown decisions explicitly.

These are content requirements, not additional mandatory headings. Reuse one
explanation for claims with the same conditions and limits; do not repeat the
whole result at every level. A portable Markdown bundle is a derived reading copy;
edit the owning sources. External distribution retains its requested scope.

## Publication-ready SVG figures

Use a figure when it helps the reader see a relationship, follow a mechanism or compare results. Use a sentence or table when it gives the answer clearly. For a report figure, create a publication-ready SVG or reuse a verified one that meets this standard.

- **Make the figure readable at print size.** Use consistent typography, spacing and contrast. Pair colors with labels, markers or line styles. Label axes and units. Show the compared conditions, normalization, denominators and uncertainty where they affect the comparison.
- **Explain how to read it.** Give the comparison and its evidence type. Identify mathematical illustrations, synthetic simulations and measurements. Link a schematic to its assumptions and equations. Link a result plot to its data and plotting code.
- **Deliver and inspect the SVG.** Save it with the report as a standalone SVG with a `viewBox` and vector geometry. Embed it near the relevant text with a relative path and descriptive alt text. Check glyphs, clipping, contrast and values at the intended size.

### Concept diagrams

Start with one worked example. Draw the objects and operations in reading order. Label what changes, what stays fixed and what is learned or measured. For example, show one token ID and embedding leading to two hidden states when the prefix changes. Use the same terms in the text and figure.

In a live explanation, show an inline preview when available. An interactive view can help when the reader needs to vary an input. Keep the figure intended for the report as a standalone SVG.

## Check the text itself

Use the following acceptance questions on an actual delivered passage, not a
filled template. No fixed word count or unchanged byte budget substitutes for them:

- Can a new reader state the purpose/question and explain why the hypothesis,
  comparison and controls can distinguish its live alternatives?
- Are observed evidence, derivation, candidate explanation and bounded conclusion
  separate? A spectrum co-occurring with failure does not identify a mediator.
- Are question confirmation, design discussion, execution approval and actual
  execution independent? A proposal alone is NOT RUN. Report an actual start,
  failure or completion from execution evidence; a missing result does not prove
  that nothing ran.
- Are conditions, baseline, metric/unit, decisive values and remaining uncertainty
  stated near the claim, with full evidence kept once under its owner?
- Is the body quick to follow without losing an essential definition or inference?
  Are full calculations and audit histories layered rather than repeated?
- Do both languages preserve objects, quantifiers, sign, scope and status? At
  first use, give a precise Chinese explanation and the necessary English term;
  avoid English shorthand, invented labels and joined words such as
  `IndependentstandardAdamW`. Use “each condition uses its own standard AdamW
  optimizer” when that is the actual operation. Do not overtranslate established
  symbols or change mathematical meaning.

Examples below are writing fixtures, **not measured experiment results**:

| Avoid | Prefer | Why |
|---|---|---|
| “Concentration caused U failure.” from co-occurrence | “Concentration and failure co-occur; direction/scale and optimizer history remain alternatives.” | Observation does not identify mechanism. |
| “C did not slow U because both losses decreased.” | “With the same model and optimizer state, U batch and coefficient, the illustrative U loss starts at 1.0. It falls to 0.9 with C supervision and to 0.8 without C supervision. The positive difference of 0.1 means less improvement with C.” | Less improvement is relative to the matched comparator, not absolute harm. |
| “The ablation confirms the pathway.” while only discussing it | “The question is confirmed; the ablation design is under discussion and NOT RUN.” | A plan is not evidence or execution approval. |
| Delete a necessary explanation to preserve length/order | Add the missing bridge briefly, move full proof to its appendix, and remove duplicate setup | Clarity and logical completeness determine the length. |

Read the delivered Markdown sequentially with figures, link targets and rich
rendering unavailable. Can a new reader state the question, why the argument or
comparison answers it, the decisive finding and what remains unresolved? Check
symbol definitions, conditions, evidence links and agreement with the source.
Check whether the body alone lets a mathematically trained new reader identify
the research object, actual steps, rationale, meaningful controls, change in
judgment and unanswered questions. Record which sources could not be accessed.
Without an independent reader, call this self-review. Path and source checks do
not establish scientific correctness or independently measured comprehension.

This adapts the clear-language ideas in
[Karpathy's post](https://x.com/karpathy/status/2105819303471976479), with complete text as the formal record and requested derived reading views. It does not impose a new report template or scientific authority. The [STE maintenance group's FAQ](https://asd-ste100.org/STE_faq.html)
supports applying short sentences, clear terms and active voice beyond maintenance
documents. The post's informal "80%" is not a compliance level.


## Reading roles: Summary, Detailed and appendices

Summary gives the reader a coherent answer: why this question matters, what
comparison was made, what happened, how the key evidence supports that reading,
and what decision remains. Start with an actual example when it makes the task
concrete. Include the decisive baseline, values and uncertainty beside the point
they explain. Put the full condition catalogue and audit history in Detailed or
its appendices. Length follows the explanation needed; it is not a compression
or completeness score.

Detailed explains the actual procedure in a reader's order: input construction,
changed and fixed quantities, why each control exists, how measurements are
computed and interpreted, results, deviations and evidence lineage. A parameter
list or directory of logs does not provide those explanations. Keep a worked
example alongside the calculation where it helps.

Appendices retain complete per-item explanations, all conditions, technical
checks, run history and raw-artifact indexes under the same Detailed owner.
The primary reading path should identify what each appendix lets the reader
verify. Full scope remains traceable without repeating the full audit in Summary.

Use the shared [review mode](research_analysis_review_contract.md#review-mode).
For explicitly requested fact-first review, defer AI mechanism judgments
throughout all three layers; otherwise distinguish facts from provisional AI
explanations within the same delivery. The scientific content and
recorded uncertainty are preserved when moving exposition between them.

## Direct writing and readable AI work

Use the shared writing skill for result explanations, briefs and technical reports. Use its Rewrite mode for focused prose edits. Keep adverse results and the uncertainty that affects the claim. [Research writing](../.agents/skills/research-writing/SKILL.md#choose-the-requested-writing-mode)

For AI work, report the completed change, evidence and next material step.
Full commands, routine checks and execution history stay in the owning record.
Requested coverage and explicit factual-first review remain intact. The
writing helper edits expression; Focus/Anchor/Protocol keep their authority.

## Small-model stage reports

Use a formal research title and keep the report date in the filename and index. Organize the argument around the research question, the comparisons that changed the answer, and the next decision. Give the decisive values, baselines and units in the body so a collaborator can assess each claim from the report alone. Reserve the appendix for supporting data that affect interpretation. Close with what the existing model can test and what result would justify changing the architecture or expanding training. [Example on mid-layer attention and sample efficiency](https://github.com/memxlife/small_model/blob/3de7dc8b176a10087cf76f511f389a5999dddeab/users/XingyuDeng/report/2026-12-02_长程推理中的中层注意力分工.md)
