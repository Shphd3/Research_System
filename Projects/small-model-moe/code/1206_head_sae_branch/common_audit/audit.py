"""Frozen per-head score interventions with identical gates and paired estimates."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from attention import HEADS, LAYERS, FEATURES, EXPERTS, BranchA0
from common_scoring import expert_scores, make_weights
from eval_panel import load_panel
from moe_baseline.train import digest, json_digest

WIDTH = 2048
ARMS = ("native", "downweight", "random_native_load", "random_downweight_load")


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_model(args):
    config = json.loads(args.config.read_text())
    branch, native = config["branch"], config["native"]
    assert config["smoke"] is False
    manifest = json.loads((args.checkpoint / "manifest.json").read_text())
    state = args.checkpoint / "state.pt"
    identity = next(x for x in manifest["files"] if x["path"] == "state.pt")
    assert manifest["complete"] and digest(state) == identity["sha256"]
    saved = torch.load(state, map_location="cpu", weights_only=False, mmap=True)
    assert saved["extra_training_state"]["stage"] == "detail"
    assert saved["extra_training_state"]["training_contract_sha256"] == json_digest(
        dict(branch=branch, a0=native, smoke=False)
    )
    assert saved["optimizer_step"] == manifest["optimizer_step"]
    cut = branch["source_step"] + branch["fade_updates"]
    gamma = branch["gamma_end"] * min(1., (manifest["optimizer_step"] - cut) / branch["detail_warmup_updates"])
    model = BranchA0(native["model"])
    model.compact(branch["sae_chunk_tokens"])
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.set_gamma(gamma if args.gamma is None else args.gamma)
    model = model.requires_grad_(False).cuda().eval()
    audit = dict(checkpoint=str(args.checkpoint), state_sha256=identity["sha256"],
                 step=manifest["optimizer_step"], tokens=manifest["tokens_seen"],
                 gamma=gamma if args.gamma is None else args.gamma, native_gamma=gamma,
                 rankone={str(i): [model.blocks[i].attn.q.rank, model.blocks[i].attn.k.rank] for i in LAYERS})
    return model, Path(branch["frozen_eval_root"]), audit


class Replay:
    """Override only the SAE expert ID; store or restore the unmodified gates."""

    def __init__(self, model):
        self.model = model
        self.saes = [model.blocks[l].attn.sae for l in LAYERS]
        self.experts = [model.blocks[l].attn.experts for l in LAYERS]
        self.count = None
        self.routes = {}
        self.gates = {}
        self.captures = {}

    @contextmanager
    def arm(self, *, weights=None, gate=None, forced=None, capture_grad=False, calibrate=False):
        self.routes, self.gates, self.captures = {}, {}, {}
        originals = [(s.forward, s.chunk) for s in self.saes]
        handles = []
        for i, (sae, (forward, chunk)) in enumerate(zip(self.saes, originals)):
            if weights is not None or calibrate:
                def chunk_hook(x, valid, reconstruct, i=i, sae=sae):
                    assert not reconstruct
                    values, ids = sae._sparse(x)
                    if calibrate:
                        n = x.shape[1]
                        off = self.offset[i]
                        keep = (torch.arange(n, device=x.device) + off).remainder(WIDTH) != 0
                        self.count[i].scatter_add_(1, ids.flatten(1),
                            ((values > 0) & keep[None, :, None]).flatten(1).long())
                        self.offset[i] += n
                    original = expert_scores(values, ids, FEATURES, EXPERTS)
                    g, route = original.softmax(-1).max(-1)
                    if weights is not None:
                        route = expert_scores(values, ids, FEATURES, EXPERTS, weights[i]).softmax(-1).argmax(-1)
                    return g, route, g.new_zeros(())
                sae.chunk = chunk_hook

            def override(*args, i=i, forward=forward):
                if forced is None:
                    g, route, error = forward(*args)
                else:
                    route = forced[i]
                    g = gate[i]
                    error = g.new_zeros(())
                if gate is not None:
                    g = gate[i]
                self.routes[i], self.gates[i] = route.detach(), g.detach()
                return g, route, error
            sae.forward = override
            if capture_grad:
                def hook(_, inputs, output, i=i):
                    probe = output.detach().requires_grad_()
                    self.captures[i] = (inputs[0].detach(), probe)
                    return probe + (output - output.detach())
                handles.append(self.experts[i].register_forward_hook(hook))
        try:
            yield
        finally:
            for s, (a,b) in zip(self.saes, originals):
                s.forward, s.chunk = a,b
            for h in handles:
                h.remove()

    def hidden(self, ids):
        with torch.autocast("cuda", torch.bfloat16):
            return self.model.forward_features(ids)[1]

    def calibrate(self, dev):
        self.count = torch.zeros(len(LAYERS), HEADS, FEATURES, device="cuda", dtype=torch.long)
        chosen = np.random.default_rng(211).choice(512, size=128, replace=False)
        with torch.no_grad(), self.arm(calibrate=True):
            for i in range(0, len(chosen), 2):
                self.offset = [0] * len(LAYERS)
                x, _ = tokens(dev, chosen[i:i+2])
                self.hidden(x)
                assert self.offset == [2 * WIDTH] * len(LAYERS)
                if (i+2) % 64 == 0:
                    print("calibration", i+2, "/", len(chosen), flush=True)
        return (self.count.float() + 1.) / (len(chosen) * (WIDTH - 1) + 2.)


def tokens(raw, seq):
    loc = np.asarray(seq)[:, None] * WIDTH + np.arange(WIDTH)
    return (torch.as_tensor(raw[loc], device="cuda", dtype=torch.long),
            torch.as_tensor(raw[loc+1], device="cuda", dtype=torch.long))


def occurrence(sparse, bins, seq):
    loc = np.asarray(seq)[:, None] * WIDTH + np.arange(WIDTH)
    ids = sparse["indices"][loc].long().numpy()
    active = sparse["values"][loc].float().numpy() > 0
    return ((bins[ids] == 0) & active).sum(-1)


@torch.no_grad()
def losses(hidden, weight, targets, derivative=False):
    records, gradients = [], []
    for x, y in zip(hidden.flatten(0, 1).split(128), targets.flatten().split(128)):
        logits = F.linear(x.float(), weight)
        records.append(F.cross_entropy(logits, y, reduction="none"))
        if derivative:
            score = logits.softmax(-1)
            score[torch.arange(y.numel(), device=y.device), y] -= 1
            gradients.append(score @ weight)
    return (torch.cat(records).reshape(targets.shape),
            torch.cat(gradients).reshape(hidden.shape) if derivative else None)


def randomize(tags, hits, seed):
    keys = [i for i in tags]
    original = torch.stack([tags[i] for i in keys]).cpu().numpy().reshape(len(LAYERS), HEADS, 2, WIDTH)
    result = original.copy()
    rng = np.random.default_rng(seed)
    for j in range(2):
        for start in range(0, WIDTH, WIDTH//4):
            positions = np.arange(start, start+WIDTH//4)
            for n in np.unique(hits[j, positions]):
                pos = positions[hits[j, positions] == n]
                before = original[:, :, j, pos]
                after = rng.permuted(before, axis=-1)
                np.testing.assert_array_equal(np.sort(before, axis=-1), np.sort(after, axis=-1))
                result[:, :, j, pos] = after
    return {i: torch.as_tensor(a.reshape(HEADS, 2*WIDTH), device="cuda") for i,a in zip(keys,result)}


def group_stat(factors, errors, labels, weights):
    """Local effective expert-gradient cosine for matching head and label."""
    x, e = F.normalize(factors.float(), dim=-1), F.normalize(errors.float(), dim=-1)
    similarity = x[0] @ x[1].T
    e = e.permute(2, 0, 1, 3)
    similarity = (e[:, 0] @ e[:, 1].transpose(-1, -2)) * similarity[None]
    members = F.one_hot(labels, EXPERTS).float().reshape(HEADS, 2, WIDTH, EXPERTS)
    members = members * weights[None, :, :, None]
    m, n = (v.transpose(-1, -2) for v in members.unbind(dim=1))
    numerator = (m * (n @ similarity.transpose(-1, -2))).sum(-1)
    denom = m.sum(-1) * n.sum(-1)
    return torch.stack((numerator.sum(-1), denom.sum(-1)), dim=-1).double().cpu().numpy()


def compute_grad(hidden, readout, captures, tail):
    probes = tuple(v[1] for v in captures.values())
    total = torch.autograd.grad(hidden, probes, readout.to(hidden), retain_graph=True)
    rare = torch.autograd.grad(hidden, probes, (readout * tail[..., None]).to(hidden))
    return total, rare


def aggregate(records, axis_values, arm_names=ARMS):
    values = np.stack(records)
    n = len(values)
    rng = np.random.default_rng(20261206)
    draw = rng.multinomial(n, np.full(n, 1/n), size=2000)
    sums = values.sum(0)
    bootstrap = (draw @ values.reshape(n, -1)).reshape(2000, *sums.shape)
    out = []
    for group, desc in axis_values:
        actual, samples = group(sums), group(bootstrap)
        rate = actual[..., 0] / actual[..., 1]
        intervals = samples[..., 0] / samples[..., 1]
        base = rate[:, 0:1]
        d = intervals - intervals[:, :, 0:1]
        out.append(dict(axis=desc, arms=arm_names, value=rate.tolist(),
                        denominator=actual[..., 1].astype(np.int64).tolist(),
                        delta_vs_native=(rate-base).tolist(), ci95=np.quantile(d,[.025,.975],axis=0).tolist(),
                        weighted_minus_own_random=(rate[:, 1] - rate[:, 3]).tolist() if len(arm_names) == 4 else None,
                        weighted_minus_own_random_ci95=np.quantile(intervals[:, :, 1]-intervals[:, :, 3],[.025,.975],axis=0).tolist() if len(arm_names) == 4 else None,
                        native_minus_own_random=(rate[:, 0] - rate[:, 2]).tolist() if len(arm_names) == 4 else None,
                        native_minus_own_random_ci95=np.quantile(intervals[:, :, 0]-intervals[:, :, 2],[.025,.975],axis=0).tolist() if len(arm_names) == 4 else None,
                        excess_over_random_delta=(rate[:, 1]-rate[:, 3]-rate[:, 0]+rate[:, 2]).tolist() if len(arm_names) == 4 else None,
                        excess_over_random_delta_ci95=np.quantile(
                            intervals[:, :, 1]-intervals[:, :, 3]-intervals[:, :, 0]+intervals[:, :, 2],
                            [.025,.975],axis=0).tolist() if len(arm_names) == 4 else None))
    return out


def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True)
    model, dataset, meta = load_model(args)
    raw, codes, bins = load_panel(dataset)
    dev = np.load(dataset/"DEV_tokens.npy", mmap_mode="r")
    replay = Replay(model)
    frequency = replay.calibrate(dev)
    choice = json.loads(args.selection.read_text()) if args.selection else {}
    selected = choice.get("selected_policy", [args.strength] * len(LAYERS))
    onset = choice.get("onset", 0.)
    weights = policy_weights(frequency, selected, onset)
    torch.save(dict(frequency=frequency.cpu(), weights=weights.cpu(), strengths=selected, onset=onset, **meta),
               args.out/"frequency.pt")
    if args.calibrate_only:
        json_write(args.out/"identity.json", meta)
        return
    if args.tune:
        tune(replay, dev, dataset, bins, frequency, args.out)
        return
    if args.live_gate:
        validate_live(replay, raw, codes, bins, weights, args.out)
        return
    order = np.random.default_rng(3391).permutation(1024)
    # Keep the historical fixed primary sample exactly. Confirmation uses its complement.
    primary = np.random.default_rng(3391).choice(1024, size=(256,2), replace=False)
    if args.confirm:
        order = order[~np.isin(order, primary.flatten())]
        seqs = order.reshape(-1, 2)[:args.pairs]
    else:
        seqs = primary[:args.pairs]
    statistics, grads, changes, energies, examples = [], [], [], [], []
    for idx, seq in enumerate(seqs):
        x, y = tokens(raw, seq)
        hits = occurrence(codes, bins, seq)
        tail = torch.as_tensor(hits, device="cuda", dtype=torch.float32)
        do_grad = idx < args.grad_pairs
        with torch.set_grad_enabled(do_grad), replay.arm(capture_grad=do_grad):
            clean = replay.hidden(x)
        gate, origin, cap = replay.gates.copy(), replay.routes.copy(), replay.captures.copy()
        if idx == 0:
            with torch.no_grad():
                replayed = replay.hidden(x)
            torch.testing.assert_close(clean.detach(), replayed, atol=0, rtol=0)
        ce, readout = losses(clean.detach(),model.output_weight,y,do_grad)
        if do_grad:
            error = compute_grad(clean, readout, cap, tail)
        del clean,readout
        with torch.no_grad():
            with replay.arm(weights=weights, gate=gate):
                alt = replay.hidden(x)
            weighted = replay.routes.copy()
            assert all(torch.equal(replay.gates[i],gate[i]) for i in gate)
            random_native = randomize(origin,hits,[71,idx])
            random_weighted = randomize(weighted,hits,[71,idx])
            labels = [origin,weighted,random_native,random_weighted]
            rows = [ce,losses(alt,model.output_weight,y)[0]]
            for tags in labels[2:]:
                with replay.arm(gate=gate,forced=tags):
                    rows.append(losses(replay.hidden(x),model.output_weight,y)[0])
                assert all(torch.equal(replay.gates[i],gate[i]) for i in gate)
        scope = (torch.ones_like(tail), tail)
        statistics.append(np.array([[[float((z*s).double().sum()),float(s.sum())]
                                      for z in rows] for s in scope]))
        changed=torch.stack([origin[i]!=weighted[i] for i in origin]).reshape(len(LAYERS),HEADS,2,WIDTH)
        changes.append(changed.sum(dim=(2,3)).cpu().numpy())
        loads=[]
        for routing in (origin,weighted):
            tags=torch.stack([o.reshape(HEADS,2,WIDTH) for o in routing.values()])
            loads.append(torch.nn.functional.one_hot(tags,EXPERTS).sum(dim=(2,3)).cpu().numpy())
        energies.append(np.stack(loads))
        if len(examples) < 12 and bool(changed.any()):
            for l,h,b,t in changed.nonzero()[:3].cpu().tolist():
                flat=b*WIDTH+t
                pos=max(0,t-19)
                examples.append(dict(sequence=int(seq[b]),position=t,layer=LAYERS[l],head=h,
                          ids=x[b,pos:t+1].tolist(), target=int(y[b,t]), tail_activations=int(hits[b,t]),
                          origin_expert=int(origin[l][h,flat]), weighted_expert=int(weighted[l][h,flat]),
                          gate=float(gate[l][h,flat]), nll=[float(z[b,t]) for z in rows]))
        if do_grad:
            g = []
            for objective, s in enumerate(scope):
                by_layer = []
                for i, (factors, _) in cap.items():
                    by_layer.append(np.stack([group_stat(factors,error[objective][i],a[i],s) for a in labels]))
                g.append(np.stack(by_layer))
            grads.append(np.stack(g))
            del cap,error
        del alt
        if (idx+1) % 32 == 0 or idx == 0:
            print(f"audit pair {idx+1}/{args.pairs}",flush=True)
    nll = aggregate(statistics, [(lambda a:a,"all")])
    coherence = aggregate(grads, [
        (lambda a:a.sum(axis=(-2,-4)), "all_heads"),
        *[(lambda a,i=i:a[...,i,:,:,:].sum(axis=-2),str(layer)) for i,layer in enumerate(LAYERS)]
    ]) if grads else []
    np.savez_compressed(args.out/"paired.npz", nll=np.stack(statistics), coherence=np.array(grads),
                        sequences=seqs, changed=np.stack(changes), loads=np.stack(energies))
    json_write(args.out/"cases.json", examples)
    meta.update(status="PASS", audit_sha256=digest(Path(__file__)), paired_sequences=seqs.size, grad_pairs=args.grad_pairs, strengths=selected,
                panel="confirm_complement" if args.confirm else "primary", onset=onset,
                interventions=ARMS, objectives=["overall","lowest_reference_sae_decile"],
                fixed_gates=True, matching_strata=["layer","head","sequence","position_quartile","tail_multiplicity"],
                average_switch_fraction=float(np.stack(changes).sum()/(seqs.size*WIDTH*len(LAYERS)*HEADS)),
                nll=nll, gradient_coherence=coherence)
    json_write(args.out/"result.json",meta)


def validate_live(replay, raw, codes, bins, weights, out):
    """Check the deployment forward, where each layer recomputes its raw confidence."""
    samples=[]
    seqs=np.random.default_rng(3391).choice(1024,size=(256,2),replace=False)[:64]
    for seq in seqs:
        x,y=tokens(raw,seq)
        tail=torch.as_tensor(occurrence(codes,bins,seq),device="cuda")
        with torch.no_grad():
            with replay.arm():
                baseline=losses(replay.hidden(x),replay.model.output_weight,y)[0]
            with replay.arm(weights=weights):
                candidate=losses(replay.hidden(x),replay.model.output_weight,y)[0]
        samples.append([[[float((l*w).double().sum()),float(w.sum())] for l in (baseline,candidate)]
                        for w in (torch.ones_like(tail),tail)])
    json_write(out/"live_gate.json",aggregate(samples,[(lambda a:a,"all")],("native","downweight"))[0])


def policy_weights(frequency, strengths, onset=0.):
    if len(strengths) != len(LAYERS):
        raise ValueError("One strength is required for each modified layer.")
    return torch.stack([make_weights(frequency[i], float(value), onset) for i, value in enumerate(strengths)])


def tune(replay, raw, dataset, bins, frequency, out):
    codes = torch.load(dataset/"DEV_codes.pt", map_location="cpu", weights_only=False)
    strengths = (.30,.65)
    policies = [[0.]*len(LAYERS), *[[a]*len(LAYERS) for a in strengths],
                *[[a if candidate == i else 0. for i in range(len(LAYERS))]
                  for candidate in range(len(LAYERS)) for a in strengths]]
    onsets = [0.] * len(policies)
    policies.extend([[a]*len(LAYERS) for a in strengths])
    onsets.extend([.08]*len(strengths))
    seqs=np.random.default_rng(907).choice(np.arange(512,1024),size=(32,2),replace=False)
    totals = np.zeros((len(policies),2),np.float64)
    denominators = np.zeros(2)
    candidates = [policy_weights(frequency, p, onset) for p, onset in zip(policies[1:], onsets[1:])]
    for index, seq in enumerate(seqs):
        x,y=tokens(raw,seq)
        hits=torch.as_tensor(occurrence(codes,bins,seq),device="cuda")
        with torch.no_grad():
            with replay.arm():
                ce=losses(replay.hidden(x),replay.model.output_weight,y)[0]
            gates=replay.gates.copy()
            rows=[ce]
            for w in candidates:
                with replay.arm(weights=w,gate=gates):
                    rows.append(losses(replay.hidden(x),replay.model.output_weight,y)[0])
        denominators += [hits.numel(),int(hits.sum())]
        totals += [[float(z.double().sum()),float((z*hits).double().sum())] for z in rows]
        if (index+1)%8==0:
            print("DEV paired sequences",2*(index+1),"/",seqs.size,flush=True)
    point=totals/denominators
    eligible=[j for j in range(1,len(policies)) if point[j,0]-point[0,0] <= .001]
    pool = eligible or list(range(1,len(policies)))
    selected=min(pool,key=lambda j:(point[j,1],sum(policies[j])))
    json_write(out/"dev_selection.json",dict(policies=policies,nll=point.tolist(),
        count=denominators.tolist(),selected_policy=policies[selected],tested_onsets=onsets,onset=onsets[selected],
        selected_index=selected, selected_satisfies_dev_overall_bound=bool(eligible)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("config","checkpoint","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pairs",default=256,type=int)
    p.add_argument("--grad-pairs",default=64,type=int)
    p.add_argument("--strength",default=.65,type=float)
    p.add_argument("--gamma",type=float)
    p.add_argument("--tune",action="store_true")
    p.add_argument("--calibrate-only",action="store_true")
    p.add_argument("--live-gate",action="store_true")
    p.add_argument("--selection",type=Path)
    p.add_argument("--confirm",action="store_true")
    run(p.parse_args())
