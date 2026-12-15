# At 500M training targets A0 leads on overall and rare next-token prediction

The first registered evaluation of Narrow896-SharedFine tests whether reducing residual width from 1,024 to 896 and using 16 narrower experts in place of eight can reach a given quality earlier. The candidate uses student-only routing, selecting four experts in every layer, with one context and three shared detail experts in each of the last four layers. At exactly 500,000,000 training targets, all three paired NLLs favor A0. Training continued beyond the evaluation. [Anchor](../../../problem_anchors/01_conditional_capacity/anchor.md) · [Protocol](protocol.md) · [Detailed](detailed.md) · [中文](summary_cn.md)

| Fixed 1,024-sequence EVAL | A0 NLL | Candidate NLL | Candidate minus A0 and paired 95% interval |
|---|---:|---:|---|
| Overall, 2,097,152 targets | 4.11294 | 4.11748 | +0.00454 [0.00334, 0.00576] |
| Rare words, 428,104 targets | 6.96054 | 6.99028 | +0.02974 [0.02557, 0.03374] |
| Low-frequency SAE band, 2,869,652 weighted events | 3.94683 | 3.96687 | +0.02004 [0.01738, 0.02273] |

The per-update sample IDs, target masks, learning rates and token counts match for all 1,908 updates. Intervals resample complete evaluation sequences in 2,000 paired draws with fixed training seeds. The candidate has yet to attain both A0 1B targets on the common grid. Its comparable measured throughput was 88,342 effective tokens/s across two two-GPU nodes, versus 104,254 on A0's single four-GPU node. [Raw paired evaluation](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/runs/formal/eval_001908.json)

All twelve deep detail experts were used with all four context identities on the frozen route panel. The assignment-weighted effective context counts span 3.58 to 3.69 across the four layers, versus 3.97 to 4.00 after exact-marginal shuffling. AI proposes reading the existing 1B and 3B milestones and comparing with a width-896 flat top-four control, changing only deep-layer eligibility. Researcher judgment remains open. [Route counts](/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/representation/candidate_routes_step_00001908.json)
