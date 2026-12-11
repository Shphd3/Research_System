"""Qualification checks for the K1 reimplementation and FFN routing arms."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import math

import torch
from torch.nn import functional as F

from model import build_model, configure_attention, sdpa_joint_slots, upstream_config
from model_moe import FastGroupedSwiGLUMoE
from model_upstream import COMMIT, upstream


def seeded_model(cfg, arm, backend, device):
    torch.manual_seed(cfg["seed"])
    return build_model(cfg, arm, backend=backend).to(device)


def tensor_error(a, b):
    return (a.float() - b.float()).abs().max().item()


def relative_error(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def check_joint(device, tol):
    q, k, v = [torch.randn(3, 4, 16, 8, device=device) for _ in range(3)]
    ks = [k, k.roll(1, dims=0), k.roll(1, dims=1)]
    vs = [v, v.roll(1, dims=0), v.roll(1, dims=1)]
    bias = torch.randn(3, 4, 16, 3, device=device)
    actual, masses = sdpa_joint_slots(q, ks, vs, bias)
    scores = torch.einsum("bhtd,bhmsd->bhtms", q, torch.stack(ks, 2)) / math.sqrt(8)
    mask = torch.ones(16, 16, dtype=torch.bool, device=device).tril()
    scores = (scores + bias.unsqueeze(-1)).masked_fill(~mask[:, None, :], -torch.inf)
    p = scores.flatten(-2).softmax(-1).reshape_as(scores)
    ref = torch.einsum("bhtms,bhmsd->bhtd", p, torch.stack(vs, 2))
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
    torch.testing.assert_close(masses, p.sum(-1), atol=tol, rtol=tol)
    return dict(values=tensor_error(actual, ref), slot_mass=tensor_error(masses, p.sum(-1)))


def check_experts(device, backend):
    kwargs = dict(d=32, n_routed=8, d_expert=24, top_k=4, max_loops=2)
    reference_class = upstream()["loop_h_explore"].SwiGLUFinGrainedMoE
    reference = reference_class(**kwargs).to(device)
    impl = FastGroupedSwiGLUMoE(**kwargs).to(device)
    impl.backend = backend
    impl.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(4, 13, 32, device=device)

    gradients = []
    for operator in (reference, impl):
        inp = x.clone().requires_grad_()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with amp:
            y, aux = operator(inp, step_idx=1)
            loss = y.float().square().mean() + aux
        loss.backward()
        gradients.append((y.detach(), aux.detach(), inp.grad, {
            n: p.grad for n, p in operator.named_parameters() if p.grad is not None
        }))
    reference_y, reference_aux, reference_dx, reference_grads = gradients[0]
    y, aux, dx, grads = gradients[1]
    assert grads.keys() == reference_grads.keys()
    errors = {"output_relative": relative_error(y, reference_y),
              "aux_abs": tensor_error(aux, reference_aux),
              "input_grad_relative": relative_error(dx, reference_dx),
              "parameter_grad_relative": {name: relative_error(grad, reference_grads[name])
                                          for name, grad in grads.items()}}
    tol = .045 if device.type == "cuda" else 1e-5
    assert max(errors["output_relative"], errors["aux_abs"], errors["input_grad_relative"],
               *errors["parameter_grad_relative"].values()) < tol, errors
    return errors


def check_models(cfg, device, backend):
    native = seeded_model(cfg, "native", backend, device)
    arms = {arm: seeded_model(cfg, arm, backend, device) for arm in ("A0", "A1", "A2")}
    native_state = native.state_dict()
    for model in arms.values():
        for name in native_state:
            assert torch.equal(native_state[name], model.state_dict()[name]), name
        assert all(weight.count_nonzero().item() == 0 for weight in model.context_gates)

    ids = torch.randint(0, cfg["vocab"], (4, cfg["seq"]), device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp:
        base_logits, base_aux = native(ids)
        base_loss, _ = native(ids, ids)
    base_loss.backward()
    result = {}
    for arm, model in arms.items():
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with amp:
            logits, aux = model(ids)
            loss, stats = model(ids, ids)
        loss.backward()
        change = tensor_error(logits, base_logits)
        tol = .003 if device.type == "cuda" else 2e-6
        torch.testing.assert_close(logits, base_logits, atol=tol, rtol=tol)
        torch.testing.assert_close(aux, base_aux, atol=tol, rtol=tol)
        torch.testing.assert_close(loss, base_loss, atol=tol, rtol=tol)
        grads = [p.grad.norm().item() for p in model.context_gates]
        assert all(math.isfinite(x) for x in grads)
        assert all(x == 0 for x in grads) if arm == "A0" else all(x > 0 for x in grads)
        ref_grads = {name: p.grad for name, p in native.named_parameters() if p.grad is not None}
        shared_grad_error = {}
        for name, p in model.named_parameters():
            if name.startswith("context_gates"):
                continue
            if p.grad is not None:
                assert name in ref_grads, name
                # Device-side grouped scatter can change the reduction order.
                shared_grad_error[name] = relative_error(p.grad, ref_grads[name])
            else:
                assert name not in ref_grads, name
        assert max(shared_grad_error.values()) < (.04 if device.type == "cuda" else 1e-5), shared_grad_error
        assert len(stats["ahead"]) == 4 and all(map(math.isfinite, stats["ahead"]))
        result[arm] = {"max_initial_logit_delta": change, "loss": loss.item(),
                       "max_shared_gradient_relative": max(shared_grad_error.values()),
                       "context_gate_gradient_norms": grads}

    for arm, model in arms.items():
        if arm in ("A1", "A2"):
            with torch.no_grad():
                for weight in model.context_gates:
                    weight.normal_(std=.02)
        cut = cfg["seq"] // 2
        edited = ids.clone()
        edited[:, cut:] = (edited[:, cut:] + 7) % cfg["vocab"]
        result[arm]["causal"] = check_prefix(model, ids, edited, cut, device)

    # Isolate the extra FFN branch from the original attention/residual path.
    model = arms["A1"]
    x = torch.randn((4, cfg["seq"], cfg["d_model"]), device=device, requires_grad=True)
    c = torch.randn((4, cfg["n_heads"], cfg["seq"], cfg["d_model"] // cfg["n_heads"]),
                    device=device, requires_grad=True)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp:
        output, aux = model._ffn_step(x, 6, c)
        loss = output.float().square().mean() + aux
    dx, dc, dw = torch.autograd.grad(loss, (x, c, model.context_gates[0]), allow_unused=True)
    assert dc is None and dx.norm().item() > 0 and dw.norm().item() > 0
    return result


@torch.no_grad()
def check_prefix(model, original, edited, cut, device):
    model.eval()
    captured = {}

    def run(ids):
        routes = {}
        def observe(event, loop, **details):
            if event == "route" and loop < 10:
                routes[loop] = details["idx"].view(ids.shape[0], ids.shape[1], -1)[:, :cut].clone()
        model.observer = observe
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with amp:
            logits, _ = model(ids)
        return logits[:, :cut].clone(), routes

    try:
        expected, routes = run(original)
        actual, changed = run(edited)
        tol = .003 if device.type == "cuda" else 2e-6
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        for layer in range(10):
            assert torch.equal(routes[layer], changed[layer]), layer
        captured = {"max_prefix_logit_delta": tensor_error(actual, expected), "all_ten_routes_identical": True}
    finally:
        model.observer = None
    return captured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--backend", default="auto", choices=("auto", "grouped", "reference"))
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1211)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    configure_attention(args.compiled)
    cfg = upstream_config()
    full = build_model(cfg, "A0")
    params = sum(p.numel() for p in full.parameters())
    extra = sum(p.numel() for p in full.context_gates)
    nonemb = sum(p.numel() for n, p in full.named_parameters() if not n.startswith(("emb", "head")))
    assert nonemb - extra == 21683200
    assert extra == 65536
    del full
    tiny = {**cfg, "d_model": 32, "n_heads": 4, "vocab": 128, "seq": 16,
            "n_routed": 8, "d_expert": 24}
    receipt = {"status": "PASS", "commit": COMMIT, "device": str(device), "torch": torch.__version__,
               "cuda": torch.version.cuda, "backend": args.backend, "full_params": params,
               "native_nonemb_params": nonemb - extra, "added_context_params": extra,
               "cross_slot": check_joint(device, 1e-4), "expert_parity": check_experts(device, args.backend),
               "arms": check_models(tiny, device, args.backend)}
    if device.type == "cuda":
        receipt["gpu"] = torch.cuda.get_device_name()
    out = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(out)
    print(out, end="")


if __name__ == "__main__":
    main()
