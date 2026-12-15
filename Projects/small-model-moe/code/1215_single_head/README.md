# Single-head attention and interference

[Question](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_02_single_head_anchor.md) · [Protocol](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [Log](../../../../research/small-model-moe/main/explore/1215_single_head/log.md)

Run commands from the Research_System root. The one-node worker snapshots the five E01 modules named in launch.sh. It selects one head before constructing any model and creates all data from the world seed. The previous run supplies only the mounted dependency archive. The local CPU check and job's GPU check use the same isolated world. No network downloads are needed.

## Check and reproduce

```bash
code=Projects/small-model-moe/code/1215_single_head
root=/data/250010109/MoE_Router/experiments/1215_single_head
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python -B "$code/test_math.py"
# The output of this optional engineering check must be a new directory.
OUT="$root/engineering-new" DEVICE=cpu python -B "$code/run.py" smoke
```

The active protocol and subanchor must match `registered/approval.sha256`. `inputs/identity.sha256` covers E01 source files and the dependency archive. To reconstruct the submitted run inspect `registered/r1/plan.txt`. The original commands used `bash "$code/launch.sh" r1 dry` and then `bash "$code/launch.sh" r1 submit`. Attempts are immutable. A new attempt needs its own number and the applicable approval.

`run.py` fits the shared starting model and switches one entire projection at a time. `diagnose.py` evaluates per-example restricted gradients and norm-matched perturbations at the same mixed checkpoint. Per-world `gradient.csv` has 42 rules × 4 matrices × (1 full + 5 bases × 3 parts). The measured fields exist only on the full rows. Partial effects are first-order estimates. For H, X and Z the source gradient is normalized by the same whole-matrix length.

## Read completed runs

```bash
out=daily_research_reports/1215/single_head_results
python -B "$code/verify.py" "$root/r1"
```

The verifier reads the registered source snapshot for the world definitions. It checks saved warm, mixed and continuation states, route overlap, valid tokens and TensorBoard tags. `register_e02.py` is a one-time registry operation for verified payloads. For an increment use the matching world, the Dense state selected in mix.json, the same slot mask and the saved gate lookup. The increment alone cannot reconstruct the model.

## Same-world diagnostic after the failed gate

The first development panel missed the eligibility threshold. [The dated amendment](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/dev_extension.md) keeps the original confirmation panel closed. `launch_dev.sh r2 dry` and then `launch_dev.sh r2 submit` selected the hash-checked four development states. The approved resource and balanced route assignments stay unchanged. `extend.py` checks the restart before continuing AdamW. An independent gradient decomposition is made on the longer-trained state.

```bash
python -B "$code/verify_dev.py" "$root/r2"
for phase in early long; do
    python -B "$code/summarize.py" "$root/r2" "$out/$phase" "$phase"
done
python -B "$code/breakdown.py" "$root" "$out"
for phase in early long; do
    python -B "$code/figure.py" "$out/$phase"
    node .agents/skills/visual-research-explanation/scripts/check-report.cjs "$out/$phase/index.html"
done
```

Generate both tables before drawing the two figures for a common scale. `same_matched_lengths` is a supplemental same-profession diagnostic. Divide each rule's first-order effect by the product of its block-to-full source and target norm ratios. It removes different proportions of energy captured in the two gradients. The total target norm still weights each rule. Use the original `extra` for the preregistered matched contrast. No fourth-stage training is inferred from either calculation.

The post hoc breakdown uses saved scores only. It matches the initial and final per-rule arrays to the ordered list of exception indices in the warm manifest. Each group pools all rules with the same initial correctness across the three training phrasings. The table includes the number of worlds represented in each group. There is no endpoint-based selection.
