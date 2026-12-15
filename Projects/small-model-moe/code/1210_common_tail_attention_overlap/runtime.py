"""Native Qwen/A0 measurement and isolated attention-row replay."""

from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


class FrozenLM:
    def __init__(self, config, spec):
        self.spec = spec
        if spec["kind"] == "qwen":
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1210_frozen_context_kv"))
            from native import load_model
            self.model, self.implementation = load_model(spec["path"])
            if spec["dtype"] == "float32":
                self.model.float()
            self.layers = [block.self_attn for block in self.model.model.layers]
            self.weight = self.model.lm_head.weight
            self.project_names = ("q_proj", "k_proj", "v_proj")
            self.head_dim = self.model.config.head_dim
        elif spec["kind"] == "a0":
            root = Path(config["a0_root"])
            sys.path.insert(0, str(root))
            from moe_baseline.model import DenseAlignedMoE
            native = json.loads((root / "configs/formal.json").read_text())["model"]
            checkpoint = root / f"runs/formal/milestones/token_{spec['tokens']:012d}"
            receipt = json.loads((checkpoint / "manifest.json").read_text())
            if receipt["tokens_seen"] != spec["tokens"] or not receipt["complete"]:
                raise ValueError(f"A0 checkpoint identity mismatch: {checkpoint}")
            state = torch.load(checkpoint / "state.pt", map_location="cpu", mmap=True, weights_only=False)
            # The native model also initializes non-persistent routing buffers.
            # These buffers are absent from state.pt and need real storage.
            self.model = DenseAlignedMoE(native)
            self.model.load_state_dict(state["model"], strict=True, assign=True)
            del state
            self.model.cuda().eval().requires_grad_(False)
            self.layers = [block.attn for block in self.model.blocks]
            self.weight = self.model.output_weight
            self.project_names = ("q", "k", "v")
            self.head_dim = native["head_dim"]
        else:
            raise ValueError(spec["kind"])

    def projections(self, layer):
        return [getattr(self.layers[layer], name) for name in self.project_names]

    def logits(self, batch):
        if self.spec["kind"] == "qwen":
            hidden = self.model.model(input_ids=batch["ids"], use_cache=False).last_hidden_state
        else:
            _, hidden = self.model.forward_features(batch["ids"])
        selected = hidden[batch["index"], batch["query"]]
        return F.linear(selected, self.weight).float()

    def losses(self, batch):
        return F.cross_entropy(self.logits(batch), batch["targets"], reduction="none")

    @contextmanager
    def attention(self, index, probe):
        target = self.layers[index]
        probe.kv_heads = self.projections(index)[1].weight.shape[0] // self.head_dim
        if self.spec["kind"] == "qwen":
            interface = self.implementation.ALL_ATTENTION_FUNCTIONS
            base = interface["sdpa"]

            def wrapped(module, query, key, value, mask, **kwargs):
                out, weights = base(module, query, key, value, mask, **kwargs)
                if module is not target:
                    return out, weights
                if mask is not None:
                    raise ValueError("Expected implicit causal attention in Qwen replay")
                scale = kwargs.get("scaling", self.head_dim ** -0.5)
                return probe.apply(query, key, value, out.transpose(1, 2), scale).transpose(1, 2), weights

            interface["sdpa"] = wrapped
            try:
                yield
            finally:
                interface["sdpa"] = base
        else:
            original_layer = target.forward

            def hooked_layer(*args, **kwargs):
                original_sdpa = F.scaled_dot_product_attention

                def wrapped(query, key, value, *sdpa_args, **sdpa_kwargs):
                    out = original_sdpa(query, key, value, *sdpa_args, **sdpa_kwargs)
                    if not sdpa_kwargs.get("is_causal") or sdpa_kwargs.get("attn_mask") is not None:
                        raise ValueError("Expected implicit causal attention in A0 replay")
                    scale = sdpa_kwargs.get("scale", self.head_dim ** -0.5)
                    return probe.apply(query, key, value, out, scale)

                F.scaled_dot_product_attention = wrapped
                try:
                    return original_layer(*args, **kwargs)
                finally:
                    F.scaled_dot_product_attention = original_sdpa

            target.forward = hooked_layer
            try:
                yield
            finally:
                target.forward = original_layer

    @contextmanager
    def displacement(self, layer, displacement):
        with ExitStack() as stack:
            offset = 0
            for projection in self.projections(layer):
                length = projection.weight.numel()
                delta = displacement[offset:offset + length].reshape(projection.weight.shape).to("cuda")
                offset += length

                def add_delta(module, inputs, output, delta=delta):
                    addition = F.linear(inputs[0].float(), delta)
                    return (output.float() + addition).to(output.dtype)

                stack.callback(projection.register_forward_hook(add_delta).remove)
            if offset != displacement.numel():
                raise ValueError("Displacement has incorrect number of QKV parameters")
            yield


def make_batch(rows, pad):
    batch_size = len(rows)
    width = max(len(row["ids"]) for row in rows)
    ids = torch.full((batch_size, width), pad, dtype=torch.long)
    evidence = torch.zeros(batch_size, width, dtype=torch.bool)
    for i, row in enumerate(rows):
        ids[i, :len(row["ids"])] = torch.tensor(row["ids"], dtype=torch.long)
        evidence[i, row["evidence"]] = True
    return {
        "ids": ids.cuda(),
        "index": torch.arange(batch_size, device="cuda"),
        "query": torch.tensor([x["query"] for x in rows], device="cuda"),
        "targets": torch.tensor([x["target_id"] for x in rows], device="cuda"),
        "distractor_id": torch.tensor([x["distractor_id"] for x in rows], device="cuda"),
        "positive": torch.tensor([x["evidence"][0] for x in rows], device="cuda"),
        "negative": torch.tensor([x["distractor"][0] for x in rows], device="cuda"),
        "evidence": evidence.cuda(),
    }


class QueryReplay:
    def __init__(self, mode, q_basis=None, k_basis=None):
        self.mode = mode
        self.q_basis = q_basis
        self.k_basis = k_basis
        self.batch = None
        self.data = None

    def apply(self, q, k, v, native, scale):
        batch = self.batch
        indices, position = batch["index"], batch["query"]
        q_row = q.transpose(1, 2)[indices, position].float()
        n_heads = q.shape[1]
        repeats = n_heads // self.kv_heads
        compact_k = k if k.shape[1] == self.kv_heads else k[:, ::repeats]
        k_row = compact_k.transpose(1, 2)[indices, batch["positive"]].float()
        if self.mode == "capture":
            self.data = (q_row.cpu(), k_row.cpu())
            return native
        if self.mode == "candidates":
            other = compact_k.transpose(1, 2)[indices, batch["negative"]].float()
            self.data = (q_row.cpu(), k_row.cpu(), other.cpu(), scale)
            return native

        expand = k if k.shape[1] == n_heads else k.repeat_interleave(repeats, dim=1)
        raw = torch.einsum("bhd,bhsd->bhs", q_row, expand.float()) * scale
        a = None
        if self.q_basis is not None:
            q_remainder = q_row - torch.einsum(
                "bhr,hdr->bhd", torch.einsum("bhd,hdr->bhr", q_row, self.q_basis), self.q_basis
            )
            expanded_basis = self.k_basis.repeat_interleave(repeats, dim=0)
            k_full = expand.float()
            k_remainder = k_full - torch.einsum(
                "bhsr,hdr->bhsd", torch.einsum("bhsd,hdr->bhsr", k_full, expanded_basis), expanded_basis
            )
            remaining = torch.einsum("bhd,bhsd->bhs", q_remainder, k_remainder) * scale
            common = (raw - remaining).transpose(1, 2)
            a = common[indices, batch["negative"]] - common[indices, batch["positive"]]
            score = remaining if self.mode == "remove" else raw
        else:
            score = raw
        visible = torch.arange(k.shape[-2], device=k.device)[None, :] <= position[:, None]
        probability = score.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
        mass = (probability * batch["evidence"][:, None, :]).sum(-1)
        self.data = (None if a is None else a.cpu(), mass.cpu())
        if self.mode == "scores":
            return native

        values = v if v.shape[1] == n_heads else v.repeat_interleave(repeats, dim=1)
        new = torch.einsum("bhs,bhsd->bhd", probability, values.float())
        output = native.transpose(1, 2).clone()
        output[indices, position] = new.to(output.dtype)
        return output.transpose(1, 2).contiguous()


def gradient_rows(model, layer, batch, verify=False):
    projections = model.projections(layer)
    recorded = {}
    with ExitStack() as stack:
        for index, proj in enumerate(projections):
            if verify:
                proj.weight.requires_grad_(True)
                stack.callback(proj.weight.requires_grad_, False)

            def collect(module, inputs, output, index=index):
                output.requires_grad_(True)
                recorded[index] = (inputs[0].detach(), output)

            stack.callback(proj.register_forward_hook(collect).remove)
        losses = model.losses(batch)
        if len(recorded) != len(projections):
            raise RuntimeError(f"QKV hook captured {list(recorded)}")
        outputs = [recorded[i][1] for i in range(len(projections))]
        derivatives = torch.autograd.grad(losses.sum(), outputs, retain_graph=verify)
        pieces = [
            torch.bmm(deriv.float().transpose(1, 2), recorded[i][0].float()).flatten(1)
            for i, deriv in enumerate(derivatives)
        ]
        errors = None
        if verify:
            direct = torch.autograd.grad(losses.sum(), [p.weight for p in projections])
            errors = [
                float((g.float().flatten() - reconstructed.sum(0)).norm() / g.float().norm().clamp_min(1e-12))
                for g, reconstructed in zip(direct, pieces)
            ]
        return torch.cat(pieces, dim=1).cpu(), losses.detach().cpu(), errors
