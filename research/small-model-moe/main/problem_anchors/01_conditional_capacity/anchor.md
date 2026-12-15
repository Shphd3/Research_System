# Can small residual width be exchanged for conditional expert capacity?

## 1. Problem Definition

Under a near-fixed total parameter budget, can a narrower residual stream and more experts reach the same overall and tail next-token quality earlier? The researcher requested this direction and one real training run. The mechanism and tests are AI proposals. [Chinese derivation](anchor_cn.md)

## 2. Physical Priors

Some fine operations recur across different coarse contexts. Pooling matching targets saves estimation variance. Different targets incur bias under pooling. A common output bottleneck bounds the number of simultaneously readable directions.

## 3. Falsifiable Hypotheses

Correct cross-context reuse should beat a degree- and frequency-matched permutation on a shared-rule teacher. An interaction teacher should expose the cost of pooling. A real narrow student can lose accuracy or wall-clock efficiency despite lower nominal multiply counts.

## 4. Mathematical Model

Separate existence of a predictor at a fixed shared width from the smallest training sample count \(N_{\epsilon,\delta}\) at which a given learning rule reaches both target risks with probability at least \(1-\delta\). For vocabulary prediction, an optimal predictor with access to retained state \(Z\) pays \(H(Y\mid Z)-H(Y\mid Z,C)=I(Y;C\mid Z)\) extra nats when it merges a potentially informative condition \(C\). This is the expected KL divergence of the condition-specific distribution from the merged one. A frozen prefix teacher \(T=f(X)\) satisfies \(I(Y;T\mid X)=0\), yet its representation can inform a restricted student that only retains \(Z\). The one-seed language model comparison measures an observed trajectory.

Define task capacity operationally by the minimum shared width that can attain prescribed population and tail risks at fixed parameter and active-compute budgets with prefix-visible routing. For whitened inputs, each condition contributes the squared Frobenius error of its predictive map divided by output dimension. With fixed incidence \(H\) and unrestricted \(q\)-by-\(r\) linear experts, the dimension of the map family is \(qr\,\mathrm{rank}(H)\). A connected coarse/skill additive graph has \(C+S-1\) independent blocks. For \(K\) orthogonal equal-energy rank-\(r\) tasks with uniform mass and flat nonzero singular spectra, a common rank-\(b\) decoder loses at least \(\max(0,1-b/(Kr))\) of normalized signal energy. Context-specific decoders of width \(r\) suffice when the context is observable. A final common decoder reinstates the rank constraint. The student’s matrix of vocabulary log odds has rank at most its residual width.

For independent scalar observations with true means \(\mu_c\), noise variance \(\sigma^2\), counts \(n_c\), total \(n\), test weights \(v_c\) and training-weighted mean \(\bar\mu\), expected split risk minus pooled risk is \(\sigma^2(\sum v_c/n_c-1/n)-\sum v_c(\mu_c-\bar\mu)^2\). For identical linear maps and Gaussian design, the per-output OLS excess risk is \(\sigma^2 r/(n-r-1)\) when \(n>r+1\). These are conditional statistical results.

For scalar group means \(\mu\), fixed incidence \(H\), independent homoscedastic observations and positive counts \(N=\mathrm{diag}(n_i)\), the fit is \(P_N\bar y\), where \(P_N=H(H^\top N H)^+H^\top N\). At test weights \(V=\mathrm{diag}(v_i)\) the exact expected excess risk is \(\|V^{1/2}(I-P_N)\mu\|^2+\sigma^2\mathrm{tr}[VH(H^\top N H)^+H^\top]\). When \(V=N/n\) with \(n=\sum n_i\), the variance term is \(\sigma^2\mathrm{rank}(H)/n\). Adding an independent coefficient to a nested model pays off if its reduction in squared predictive bias exceeds \(\sigma^2/n\). With tail-only weights the trace captures the larger variance cost of sparsely supported directions.

For the advisor's rank-one example let \(y=u v^\top x\) with known unit \(u\), unknown unit \(v\), isotropic Gaussian input and noiseless observations. Minimum-norm regression recovers \(P_S v\) from the span \(S\) of the \(n\) independent inputs. The expected relative test error is \((1-n/d)_+\), because \(\mathbb E[P_S]=\min(n,d)I/d\). Reaching 10% requires 900 examples at width 1,000 or 9,000 at width 10,000. Known common support of dimension \(r\) replaces \(d\) by \(r\) in both cases.

With exact expert maps and true skill \(s\), choosing skill \(j\) incurs \(\mathbb E\|(M_{c,s}-M_{c,j})z\|^2/q\) per output. A frozen teacher gives prefix cues. Mask the target features from the cues and compare true assignments with permutations that preserve actual load. Specify separately where the teacher runs at training and inference.

**An exact width versus expert-count trade.** Suppose observable condition \(i\) has probability \(p_i\) and target \(M_i x\), with identity input second moment in every condition. For a fixed partition, a single selected expert and a common learned output head of width \(d\), define \(p_g\) as group mass and \(B_g\) as its probability-weighted mean target map. The optimal per-output population prediction error is

\[
R^*(d,g)=q^{-1}\!left[\sum_i p_i\|M_i-B_{g(i)}\|_F^2+
\sum_{j>d}\lambda_j\!\left(\sum_g p_gB_gB_g^\top\right)\right].
\]

The within-group deviations sum to zero, so the squared risk separates into within-group variation and the error of reconstructing each group mean. The best common output subspace retains the top \(d\) eigenvectors of the weighted group-mean covariance. The two terms quantify distinct losses from merging contexts and constraining all outputs to a shared space. For input width \(r\), output width \(q\) and \(E\) active groups, stored parameters and per-example linear MACs are \(d(q+rE)\) and \(d(q+r)\), respectively. Evaluate the same fitted maps under tail weights to assess joint attainment. Re-optimizing the tail subspace changes the predictor.

## 5. Computational Realization

Compare synthetic shared and interaction teachers using paired streams, an equal-budget rewire, a dense additive equivalence control and a common-output bottleneck control. Compare held-out SAE reads at equal leaf budget, calibrate a feature readout on held-out contrastive tasks, and train [Narrow896-SharedFine](../../experiments/01_conditional_capacity/E01_narrow896_shared_fine/protocol.md) against the historical A0.

## 6. Minimal Falsification Tests

A matched rewire achieving the same risk weakens the proposed grouping mechanism. Persistent overall or tail loss under equal tokens weakens the real architecture choice. The real intervention changes width, granularity and routing together.

## 7. Current Evidence

Strict nesting of all observed feature supports is stronger than stochastic activation on a single tree path. Three texts can enter one leaf while features fire on texts {1,2} and {2,3}, respectively. Their crossing supports test strict nesting. Comparing accessible hidden detail on the same positions with exactly two leaf calls tests the routing restriction more directly.

On Gemma domain groups, mean conditional shallow-group coverage given a deep group was 63.9%, versus 54.7% for matched random groups. Median depth-2 best-expert capture was 47.9%. Residual overlap coexists with local statistical ordering. [Original measurement](../../../../../Projects/small_model/users/ruijunHuang/tree_moe_report/report.md)

## 8. Claim Boundary And Next Decision

Geometry, readout, local transfer and training efficiency have distinct endpoints. The researcher’s mechanism verdict is Unknown. Judge the candidate against A0 at actual common measurements, with both quality targets and cost. [Dated evidence](../../explore/1128_feature_grouping/log.md)

On November 29, the matched-storage synthetic test gave the predicted reversal in the two populations. At 500M real training targets the candidate trailed A0 on overall, rare-word and low-SAE NLL. Read the next measured milestones and isolate deep routing with a width-896 flat control. [First measured milestone](../../experiments/01_conditional_capacity/E01_narrow896_shared_fine/summary.md)
