# Narrow896-SharedFine training protocol

## 0. Approval Snapshot

APPROVED_FOR_EXECUTION on Nov 29 Beijing time. The researcher delegated the architecture choice and authorized one four-H100 reserved training trajectory up to 50 billion valid targets, with researcher-controlled early termination. Mechanism judgment is Unknown. [Anchor](../../../problem_anchors/01_conditional_capacity/anchor.md) · [Chinese contract](protocol_cn.md)

## 1. Terminology

Residual width is the inter-layer channel dimension. Expert width counts SwiGLU intermediate units. A valid token is a supervised next-token target in a completed update.

## 2. Anchor Alignment

Tests conditional predictive capacity under narrower shared representations and more experts.

## 3. Tested Hypothesis

Cross-context skill reuse may reach a joint overall/tail quality target sooner.

## 4. Rival Explanations

Granularity, the tied vocabulary head, initialization, load and dispatch costs may dominate.

## 5. Data Construction And Provenance

Reuse historical A0 DCLM, tokenizer, 2,048-token sequences, four reference lanes, effective batch of 262,144 except exact milestone boundaries and a 30B unique-token training cap applied to the 302,089,493,820-token source view. Repeated data count toward the 50B ceiling. Verify global sample/mask fingerprints and manifests.

## 6. Learning Task And Permitted Supervision

Student-prefix routing. Optimize globally token-weighted next-token cross entropy. The online load bias is updated outside the objective. SAE bins are an evaluation measurement.

## 7. Architecture

Eight layers and 16Q/8KV heads of width 128 for both. A0 has a 1,024 residual and top two of eight width-1,536 experts. The candidate has an 896 residual and 16 width-960 experts per layer. The first four layers take four globally. The final four take one of four context experts and three of twelve universally accessible fine experts. Normalize the joint four unbiased gate probabilities. Candidate/A0 parameter counts are 510,608,256/507,988,992. Counted linear forward MACs per target are 262,864,896/281,477,120.

## 8. Optimization

Match A0 BF16, AdamW 0.9/0.95, epsilon 1e−8, peak LR 0.0003, 1,000-step warmup then constant, matrix decay 0.1 and clipping at 1.

## 9. Conditions, Seed And Checkpoints

Seed 17. Copy compatible slices and disjoint original expert units from the same A0 initial checkpoint. Initialize 66,117,632 new parameters independently in the original distribution; 444,490,624 parameters are inherited. Preserve complete resumable states and A0’s exact milestone schedule.

## 10. Primary Metric And Frozen Analysis

At shared measured 0.5/1/3B milestones compare paired overall and rare-word NLL on 1,024×2,048 held-out targets, with 428,104 rare occurrences. Bootstrap whole sequences and reaggregate their denominators. Report first joint attainment on the common grid for A0’s 1B targets, overall NLL 3.779426355205364 and rare NLL \(\log(532.0316215792224)\). Censor unattained values and mark missing comparisons.

## 11. Secondary Metrics And Guards

Report SAE bands (event-weighted), 32-sequence validation, actual throughput, load, useful tokens and device-hours separately.

## 12. Known Cases

True sharing and context-dependent synthetic interactions give opposing predictions. Geometric coverage and local loss transfer have different endpoints.

## 13. Scientific Procedure

Use one allocated 2×2 reserved H100 job. Train three updates, verify distributed initialization, token counts, gate gradients, TensorBoard and a full checkpoint, then resume the same trajectory to the authorized cap.

## 14. Algorithm, Output And Provenance

Project code retains the worker, model and configuration. The frozen release verifies code digests at launch. The execution root retains job/evidence receipts, metrics, TensorBoard and full checkpoints. Input IDs and exact locations are in the Chinese contract. [Code](../../../../../../Projects/small-model-moe/code/narrow_residual_moe) · [Execution](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/)

## 15. Success, Failure And Insufficient Evidence

Earlier joint attainment supports this specific setup. Tail improvement with degraded overall quality is a trade-off. Contradictory or missing comparisons remain unresolved.

## 16. Scope Of Claims

The real treatment bundles narrow width, expert granularity and deep routing. Isolating each requires matched additional arms.

## 17. Freeze And Amendments

Freeze the scientific comparisons before submission. Append the actual release, measured hardware and checkpoint evidence in the [dated log](../../../explore/1128_feature_grouping/log.md).
