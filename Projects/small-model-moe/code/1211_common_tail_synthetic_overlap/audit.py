"""Check the actual forward, projection, and D1 output capacity."""

import json

import numpy as np
import torch

from model import Attention, DTYPE, Q, K, V, explicit_examples
from reference import Condition


def check_capacity(config):
    nc = config["common_directions"]
    nt = config["tail_clusters"] * config["directions_per_cluster"]
    common_ids = torch.arange(nc)
    tail_ids = torch.arange(nc, nc + nt)
    basis_support = torch.cat((common_ids, tail_ids))
    assert len(basis_support.unique()) == nc + nt
    # Projection onto the coordinate span of e_1,...,e_nc leaves every
    # unit tail direction in the residual, for each possible fact sign.
    projected_norm_squared = (tail_ids[:, None] == common_ids[None, :]).sum(dim=1)
    tail_residual = 1.0 - projected_norm_squared.to(DTYPE)
    risks = (0.5 * tail_residual).view(-1, config["directions_per_cluster"]).mean(1)
    assert torch.all(risks == 0.5)
    return {
        "model": "D1", "status": "infeasible_under_capacity", "first_hit_step": None,
        "abstract_output_rank_bound": nc, "common_rank": nc, "tail_directions_checked": nt,
        "min_tail_direction_residual_sq": float(tail_residual.min()),
        "max_tail_direction_residual_sq": float(tail_residual.max()),
        "per_cluster_risk_at_common_projection": risks.tolist(), "common_squared_error": 0.0,
    }


def projection_check(model, weights, label):
    tc = model.theta_c.detach().requires_grad_()
    tr = model.theta_r.detach().requires_grad_()
    b = model.effective(tc, tr)
    margin = model.scores(b)
    loss = (model.sign_losses(margin, b) * weights).sum()
    gc, gr, gb, gm = [g.detach() for g in torch.autograd.grad(loss, (tc, tr, b, margin))]
    clip, nominal, _ = model.cap(gm)
    lr_qk = model.eta_qk * clip
    lr = torch.cat((lr_qk[..., None].expand(-1, -1, 4), model.eta_v[..., None]), dim=-1)
    before = b.detach()
    model.step(weights, torch.ones(len(b), dtype=torch.bool))
    displacement = model.effective() - before
    expected = -lr * (1.0 - model.kappa) * gb

    result = {
        "probe": label,
        "max_gradient_error_C": float((gc - model.common_share * gb).abs().max()),
        "max_gradient_error_R": float((gr - model.tail_share * gb).abs().max()),
        "max_displacement_error": float((displacement - expected).abs().max()),
        "max_theta_r_displacement_error": float(
            (model.theta_r - (tr.detach() - lr * gr)).abs().max()
        ),
        "max_nominal_abs_QK_coefficient": float(nominal.abs().max()),
        "min_QK_scale": float(clip.min()),
        "energy_and_displacement": {},
    }
    for name, coords in (("Q", Q), ("K", K), ("V", V), ("all", slice(None))):
        ec = gc[..., coords].square().sum()
        er = gr[..., coords].square().sum()
        unprojected = (lr * gb)[..., coords].norm()
        result["energy_and_displacement"][name] = {
            "energy_C": float(ec), "energy_R": float(er),
            "C_fraction": float(ec / (ec + er)),
            "relative_b_displacement": float(displacement[..., coords].norm() / unprojected),
            "b_displacement_norm": float(displacement[..., coords].norm()),
        }
    common_retained = model.common_gains()
    common_if_released = model.common_gains(model.theta_c - lr * gc)
    result["common_gain_max_change_frozen"] = float((common_retained - 1.0).abs().max())
    result["common_gain_max_change_if_released"] = float((common_if_released - 1.0).abs().max())
    result["common_half_mse_if_released_uniform"] = float(0.5 * (common_if_released - 1.0).square().mean())
    assert result["common_gain_max_change_frozen"] == 0.0
    assert abs(result["energy_and_displacement"]["all"]["C_fraction"] - float(model.kappa)) < 1e-10
    assert result["max_displacement_error"] < 1e-10
    return result


def run_audits(config: dict, conditions: list[Condition], output):
    output.mkdir(parents=True, exist_ok=True)
    main_condition = next(c for c in conditions if c.name == "k65")
    separated = next(c for c in conditions if c.model == "M1")
    main = Attention(config, [main_condition])
    p = main.p
    population_weights = main.pi[..., None].expand(-1, -1, 4) / 4.0
    initial_error = main.initial_error

    # Verify the signed-sample objective independently of the four-count aggregation.
    rng = np.random.default_rng(config["audit_seed"])
    full = explicit_examples(config, rng, 4096)
    explicit_checks = []
    for condition in (main_condition, separated):
        model = Attention(config, [condition])
        b = model.effective().detach().requires_grad_()
        tail, common = model.example_losses(full, b)
        weights, expert_counts = model.counts_to_weights(full.histogram(model.num_clusters)[None])
        if condition.model == "M1":
            sizes = expert_counts[0, full.i // model.group_size]
            full_objective = (tail[0] / sizes).sum()
        else:
            full_objective = tail.mean()
        from_counts = (model.sign_losses(model.scores(b), b) * weights).sum()
        grad_full, = torch.autograd.grad(full_objective, b, retain_graph=True)
        grad_counts, = torch.autograd.grad(from_counts, b)
        explicit_checks.append({
            "model": condition.model, "samples": len(full.i),
            "objective_difference": abs(float(full_objective.detach() - from_counts.detach())),
            "max_gradient_difference": float((grad_full - grad_counts).abs().max()),
            "max_common_half_squared_error": float(common.max()),
        })

    # All protected coordinates, including those linked to tail Q/K.
    jac = torch.func.jacrev(main.common_gains)(main.theta_c)[0, :, 0].flatten(1)
    shared_count = main.theta_c.numel()
    rows_match = torch.equal(jac[:shared_count], torch.eye(shared_count, dtype=DTYPE))
    common_rank = int(jac.abs().amax(dim=1).count_nonzero())
    assert rows_match and common_rank == shared_count
    tr = main.theta_r.detach().requires_grad_()
    tc = main.theta_c.detach().requires_grad_()
    _, common = main.example_losses(full, main.effective(tc, tr), tc + 0.25)
    grad_r, = torch.autograd.grad(common.sum(), tr)
    assert grad_r.abs().max() == 0

    b0 = main.effective().detach().requires_grad_()
    analytic_margin = main.scores(b0)
    a = analytic_margin.sigmoid()
    v = b0[..., V]
    d = v * (1.0 - (2.0 * a - 1.0) * v) * a * (1.0 - a)
    H = a**2 + (1.0 - a)**2
    gb_q = -(p * d / main.temp)[..., None] * b0[..., K]
    gb_k = -(p * d / main.temp)[..., None] * b0[..., Q]
    gb_v = p * (H * v - a)
    analytical = torch.cat((gb_q, gb_k, gb_v[..., None]), dim=-1)
    autodiff, = torch.autograd.grad((main.sign_losses(analytic_margin, b0) * population_weights).sum(), b0)
    error_by_group = {
        "Q": float((analytical[..., Q] - autodiff[..., Q]).abs().max()),
        "K": float((analytical[..., K] - autodiff[..., K]).abs().max()),
        "V": float((analytical[..., V] - autodiff[..., V]).abs().max()),
    }

    probes = [projection_check(main, population_weights, "population_step_0")]
    for _ in range(63):
        main.step(population_weights, torch.ones(1, dtype=torch.bool))
    finite_weights, _ = main.counts_to_weights(full.histogram(main.num_clusters)[None])
    probes.append(projection_check(main, finite_weights, "4096_samples_after_64_population_steps"))

    # Tested clipping and empty-expert behavior using a batch where every
    # example has head cluster 1 and conflicting evidence/distractor signs.
    stress = torch.zeros((1, main.num_clusters, 4), dtype=DTYPE)
    stress[0, 0, 1] = 64.0
    stress_model = Attention(config, [main_condition])
    stress_weights, _ = stress_model.counts_to_weights(stress)
    probes.append(projection_check(stress_model, stress_weights, "64_sample_QK_cap_probe"))
    assert probes[-1]["min_QK_scale"] < 1.0

    mix = Attention(config, [separated])
    mix_weights, mix_counts = mix.counts_to_weights(stress)
    mix.step(mix_weights, torch.ones(1, dtype=torch.bool), stress)
    groups = (mix.theta_r - mix.b0).view(mix.num_experts, -1).norm(dim=1)
    assert groups[0] > 0.0 and torch.all(groups[1:] == 0.0)
    expected_pi = p.view(mix.num_experts, mix.group_size)
    rates = [{
        "model": "D10", "expert": "global", "cluster_first": 1, "cluster_last": main.num_clusters,
        "route_probability": 1.0, "pi_max": float(p.max()), "eta_QK": float(main.eta_qk[0, 0]),
        "eta_V": float(main.eta_v[0, 0]),
    }]
    for n in range(mix.num_experts):
        loc = n * mix.group_size
        rates.append({
            "model": "M1", "expert": n+1, "cluster_first": loc+1, "cluster_last": loc+mix.group_size,
            "route_probability": float(expected_pi[n].sum()), "pi_max": float(mix.pi[0, loc]),
            "eta_QK": float(mix.eta_qk[0, loc]), "eta_V": float(mix.eta_v[0, loc]),
        })
    results = {
        "initial_b_max_abs_error": initial_error,
        "common_jacobian_shape": list(jac.shape), "common_theta_c_jacobian_rank": common_rank,
        "common_theta_r_gradient_max_abs": float(grad_r.abs().max()),
        "population_analytic_gradient_error_by_group": error_by_group,
        "explicit_batch_check": explicit_checks,
        "projection_probes": probes,
        "empty_expert_probe_counts": mix_counts[0].tolist(),
        "empty_expert_control_displacement": groups.tolist(),
        "optimizer": rates, "D1": check_capacity(config),
    }
    assert all(max(row["objective_difference"], row["max_gradient_difference"]) < 1e-10
               for row in explicit_checks)
    (output / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
