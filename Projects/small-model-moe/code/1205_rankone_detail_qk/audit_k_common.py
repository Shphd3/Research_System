"""Frozen detail-K interventions with native Q/V and RMS scale locked."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from a0_formal import import_native, sha
from detail_model import RankOneDetailA0
from train import prepare_rank_shapes

CANDIDATES = ("residual", "full", "random_17", "random_29", "random_43")


def rotary(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class LockedAttention:
    def __init__(self, model):
        self.sites = [(i, model.layers[i].self_attn) for i in model.detail_layers]
        self.original = {i: layer.forward for i, layer in self.sites}
        self.rotations = {}
        for i, layer in self.sites:
            for condition in CANDIDATES[2:]:
                generator = torch.Generator().manual_seed(int(condition.split("_")[1]) + 1000*i)
                random = torch.randn(layer.nk, layer.d, layer.d, generator=generator)
                self.rotations[i, condition] = torch.linalg.qr(random).Q.cuda()
        self.energy_error = 0.

    def install(self):
        for index, layer in self.sites:
            def forward(site, hidden, cos, sin, *, valid=None, layer_index=index):
                if valid is not None:
                    raise ValueError("Audit is inference only.")
                return self.forward(layer_index, site, hidden, cos, sin)

            layer.forward = MethodType(forward, layer)

    def forward(self, index, site, hidden, cos, sin):
        if self.condition == "capture":
            # Mirror the published two attention branches.
            qc, qr = site.q_proj.forward_split(hidden)
            kc, kr = site.k_proj.forward_split(hidden)
            v = site.heads(site.v_proj(hidden), site.nk)
            shared = site.attention(site.position(qc + qr, site.q_norm, site.nq, cos, sin),
                                    site.position(kc + kr, site.k_norm, site.nk, cos, sin), v)
            delta, gate, _, _ = site.q_side(hidden, qr)
            if site.q_proj.rank:
                from rankone import span_basis
                basis = span_basis(site.q_proj.u.detach()).to(delta.dtype)
                delta = delta - (delta @ basis) @ basis.T
            q = site.position(qr + delta, site.q_norm, site.nq, cos, sin)
            q = q * gate[:, None, :, None].to(q.dtype)
            key = site.position(kr, site.k_norm, site.nk, cos, sin)
            scale = torch.rsqrt(site.heads(kr, site.nk).float().square().mean(-1, keepdim=True) + site.k_norm.eps)
            common = site.heads(kc, site.nk).float() * scale * site.k_norm.weight.float()
            self.cache[index] = (q, key, v, shared, common, cos.float(), sin.float())
        else:
            q, key, v, shared, _, _, _ = self.cache[index]
            key = self.keys(index, self.condition)
        detail = site.attention(q, key, v)
        merged = torch.lerp(shared, detail, site.mix_logit.sigmoid().to(shared.dtype))
        return site.o_proj(merged.transpose(1, 2).flatten(2)), None, None

    def keys(self, index, condition):
        _, residual, _, _, common, cos, sin = self.cache[index]
        if condition == "residual":
            return residual
        with torch.autocast("cuda", enabled=False):
            changed = common
            if condition.startswith("random"):
                deletion = torch.einsum("bhtd,hde->bhte", common, self.rotations[index, condition])
                norm = common.norm(dim=-1)
                error = ((deletion.norm(dim=-1) - norm).abs() / norm.clamp_min(1e-8)).max()
                self.energy_error = max(self.energy_error, float(error))
                changed = changed - deletion
            return (residual.float() + rotary(changed, cos, sin)).to(residual.dtype)

    def hidden(self, model, inputs, condition):
        self.condition = condition
        if condition == "capture":
            self.cache = {}
        return model.forward_features(inputs)[1]


def corpus_loss(model, hidden, target):
    return torch.cat([F.cross_entropy(F.linear(h, model.output_weight).float(), y, reduction="none")
                      for h, y in zip(hidden.flatten(0, 1).split(128), target.flatten().split(128))]).view_as(target)


def prepare_cases(tokenizer_path, panel):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    pairs = defaultdict(list)
    with panel.open() as f:
        for row in csv.DictReader(f):
            inputs = encode(row["prefix"])
            gold, = encode(row["expected"])
            wrong, = encode(row["alternative"])
            assert len(inputs) == int(row["position"]) + 1
            name_pos = sorted(map(int, row["evidence_positions"].split()))
            role_pos = sorted(map(int, row["changed_positions"].split()))
            assert len(name_pos) == len(role_pos) == 2
            spans = {inputs[n]: list(range(min(n, role), max(n, role)+1))
                     for n, role in zip(name_pos, role_pos)}
            assert spans[gold] and spans[wrong] and max(spans[inputs[name_pos[0]]]) < min(spans[inputs[name_pos[1]]])
            pairs[row["pair"]].append(dict(row, ids=inputs, gold=gold, wrong=wrong, spans=spans))
    for p in pairs.values():
        assert len(p) == 2 and p[0]["gold"] == p[1]["wrong"]
        assert p[0]["ids"][-1] == p[1]["ids"][-1] and sorted(p[0]["ids"]) == sorted(p[1]["ids"])
        changed = [i for i, (x, y) in enumerate(zip(p[0]["ids"], p[1]["ids"])) if x != y]
        assert changed == sorted(map(int, p[0]["changed_positions"].split()))
        assert p[0]["spans"] == p[1]["spans"]
    return [row for pair in pairs.values() for row in pair]


def retrieval(model, audit, panel, output, native_forward):
    results = []
    for case in panel:
        inp = torch.tensor([case["ids"]], device="cuda")
        gold, wrong = case["gold"], case["wrong"]
        g, w = case["spans"][gold], case["spans"][wrong]
        gi = case.get("gold_pos", case["ids"].index(gold))
        wi = case.get("wrong_pos", case["ids"].index(wrong))
        with torch.autocast("cuda", torch.bfloat16):
            clean = native_forward(inp)[1]
            cached = audit.hidden(model, inp, "capture")
            torch.testing.assert_close(cached, clean, rtol=0, atol=0)
            for condition in CANDIDATES:
                hidden = cached if condition == "residual" else audit.hidden(model, inp, condition)
                answer = F.linear(hidden[0, -1], model.output_weight[[gold, wrong]]).float()
                margin = float(answer[0]-answer[1])
                for index, site in audit.sites:
                    q = audit.cache[index][0][0, :, -1].float()
                    key = audit.keys(index, condition)[0].repeat_interleave(site.nq//site.nk, 0).float()
                    with torch.autocast("cuda", enabled=False):
                        logits = (key * q[:, None]).sum(-1) / site.d**.5
                    weights = logits.softmax(-1)
                    results.append(dict(pair=case["pair"],side=case["side"],family=case["family"],
                        prefix=case["prefix"],expected=case["expected"],alternative=case["alternative"],
                        layer=index,condition=condition,gold_span=" ".join(map(str,g)),wrong_span=" ".join(map(str,w)),
                        gold_mass=float(weights[:,g].sum(-1).mean()),wrong_mass=float(weights[:,w].sum(-1).mean()),
                        gold_name_mass=float(weights[:,gi].mean()),wrong_name_mass=float(weights[:,wi].mean()),
                        score_margin=float((logits[:,g].mean(-1)-logits[:,w].mean(-1)).mean()),
                        answer_margin=margin,answer_nll=float(F.softplus(-torch.tensor(margin)))))
    with (output/"retrieval.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def load_checkpoint(config, checkpoint, out):
    cfg = json.loads(config.read_text())
    ref = json.loads(checkpoint.with_suffix(".json").read_text())
    observed, _ = (out/"checkpoint.sha256").read_text().split(maxsplit=1)
    assert ref["sha256"] == observed and ref["tokens"] == 5_000_000_000
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    assert state["config_digest"] == sha(config) and state["tokens"] == ref["tokens"] and state["step"] == ref["step"]
    native, *_ = import_native(cfg)
    model = RankOneDetailA0(native(cfg["a0_reference"]["native_contract"]["model"]), cfg)
    prepare_rank_shapes(model, state["ranks"])
    model.load_state_dict(state["model"], strict=True)
    ranks = state["ranks"]
    del state
    model.cuda().eval()
    return model, cfg, ranks, observed


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    model, cfg, ranks, observed = load_checkpoint(args.config, args.checkpoint, out)
    prior = np.load(args.replay)["results"]
    raw = np.load(cfg["evaluation"]["token_file"], mmap_mode="r")
    weights = np.load(args.weights, mmap_mode="r").reshape(1024, 2048, 10)
    assert raw.shape == (1024*2048+1,) and prior.shape == (1024, 11, 2)
    audit = LockedAttention(model)
    device = torch.device("cuda")
    pilot = torch.as_tensor(raw[np.arange(4096)].reshape(2,2048).copy(), device=device)
    with torch.autocast("cuda", torch.bfloat16):
        ordinary = model.forward_features(pilot)[1]
        audit.install()
        clean = audit.hidden(model, pilot, "capture")
        replay = audit.hidden(model, pilot, "residual")
    torch.testing.assert_close(ordinary, clean, atol=0, rtol=0)
    torch.testing.assert_close(ordinary, replay, atol=0, rtol=0)
    audit.cache = {}
    print("Residual fixed-Q/V smoke reproduced native hidden states bit for bit.", flush=True)
    panel = prepare_cases(args.tokenizer, args.panel)
    # Retrieval checks clean capture against native on each prompt.
    for i, site in audit.sites:
        site.forward = audit.original[i]
    clean_forward = model.forward_features
    def unpatched(inputs):
        for i, site in audit.sites:
            site.forward = audit.original[i]
        try:
            return clean_forward(inputs)
        finally:
            audit.install()
    retrieval(model, audit, panel, out, unpatched)
    counts = np.concatenate([np.full((1024,1),2048), weights.sum(axis=1, dtype=np.int64)], axis=1)
    np.testing.assert_array_equal(counts, prior[:,:,1])
    sums = np.empty((len(CANDIDATES), 1024, 11), dtype=np.float64)
    for start in range(0,1024,2):
        ind = np.arange(start*2048,(start+2)*2048).reshape(2,2048)
        inp = torch.as_tensor(raw[ind], device=device)
        gold = torch.as_tensor(raw[ind+1], device=device)
        with torch.autocast("cuda", torch.bfloat16):
            baseline = audit.hidden(model, inp, "capture")
            for arm, name in enumerate(CANDIDATES):
                hidden = baseline if name=="residual" else audit.hidden(model, inp, name)
                values = corpus_loss(model, hidden, gold).cpu().numpy().astype(np.float64)
                sums[arm,start:start+2,0] = values.sum(axis=1)
                sums[arm,start:start+2,1:] = np.einsum("bt,btk->bk",values,weights[start:start+2])
        audit.cache = {}
        if (start+2)%128==0:
            print(f"EVAL {start+2}/1024 sequences across {len(CANDIDATES)} conditions", flush=True)
    assert np.isfinite(sums).all() and audit.energy_error < 5e-5
    replay_error = ((sums[0] - prior[:,:,0]).sum(0) / counts.sum(0)).tolist()
    assert max(map(abs,replay_error)) < 1e-3,replay_error
    np.savez_compressed(out/"corpus_sums.npz", conditions=CANDIDATES, sums=sums, counts=counts)
    (out/"receipt.json").write_text(json.dumps(dict(status="PASS",checkpoint=str(args.checkpoint),
        checkpoint_sha256=observed,eval_tokens_sha256=sha(cfg["evaluation"]["token_file"]),
        eval_weights_sha256=sha(args.weights),panel_sha256=sha(args.panel),
        config_sha256=sha(args.config),runtime=torch.__version__,gpu=torch.cuda.get_device_name(),
        ranks=ranks,energy_relative_max_error=audit.energy_error,residual_native_eval_deltas=replay_error,
        native_hidden_bitwise=True,sequence_count=1024,case_count=len(panel)),indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "out", "replay", "weights", "tokenizer", "panel"):
        p.add_argument("--"+name, type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
