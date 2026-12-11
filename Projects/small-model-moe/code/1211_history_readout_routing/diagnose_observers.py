"""Model observers keep only sampled positions and aggregate diagnostics."""

from collections import defaultdict

import numpy as np
import torch

from diagnose_metrics import sampled_joint_attention


def cpu(tensor):
    return tensor.detach().float().cpu().numpy()


class StateSample:
    def __init__(self, positions, lag=None):
        self.positions = positions
        self.lag = lag
        self.sample = defaultdict(list)
        self.neighbor = defaultdict(list)

    def record(self, label, samples):
        self.sample[label].append(cpu(samples.index_select(1, self.positions)))
        if self.lag is not None:
            self.neighbor[label].append(cpu(samples.index_select(1, self.positions + self.lag)))

    def reset_slots(self):
        self.bank_count = 0

    def __call__(self, event, loop, **val):
        if event == "state":
            for hook in ("before_attn", "after_attn", "after_ffn"):
                if val.get(hook) is not None:
                    self.record((loop, hook), val[hook])
        if event != "kv":
            return
        if loop == 0:
            self.record((loop, "K0"), val["keys"][0].transpose(1, 2).flatten(2))
            self.record((loop, "V0"), val["values"][0].transpose(1, 2).flatten(2))
            self.reset_slots()
            return
        keys = val.get("bank_keys", ())
        values = val.get("bank_values", ())
        for slot in range(self.bank_count, len(keys)):
            self.record((loop, f"K{slot + 1}"), keys[slot].transpose(1, 2).flatten(2))
            self.record((loop, f"V{slot + 1}"), values[slot].transpose(1, 2).flatten(2))
        self.bank_count = len(keys)


def to_heads(value, q, pos):
    if value is None:
        return None
    batch, heads, length, dh = q.shape
    if value.ndim == 1:
        value = value[None, :, None].expand(batch, heads, length)
    elif value.ndim == 4:
        value = value.mean(-1)
    elif value.shape == (batch, length, heads * dh):
        value = value.reshape(batch, length, heads, dh).mean(-1).transpose(1, 2)
    if value.shape != (batch, heads, length):
        raise ValueError(f"Expected {batch, heads, length}, got {tuple(value.shape)}")
    return cpu(value.index_select(-1, pos)).transpose(0, 2, 1)


class SlotSample:
    def __init__(self, positions, *, softcap):
        self.positions = positions
        self.softcap = softcap
        self.samples = defaultdict(list)
        self.source_gates = []

    def __call__(self, event, loop, **val):
        if event != "kv":
            return
        q, keys = val["query"], val["keys"]
        if loop == 0:
            self.source_gates = []
        while len(self.source_gates) < len(val.get("bank_keys", ())):
            self.source_gates.append(to_heads(val["source_v0"], q, self.positions))
        p, distance = sampled_joint_attention(q, keys, val.get("bias"),
                                             self.positions, val.get("mask"),
                                             self.softcap if loop == 0 else None)
        if val.get("slot_mass") is not None:
            p = val["slot_mass"].index_select(-2, self.positions).float()
        slots = p.shape[-1]
        fields = {
            "p": cpu(p).transpose(0, 2, 1, 3),
            "distance": cpu(distance).transpose(0, 2, 1, 3),
        }
        slot_ids = val.get("slot_ids", ())
        if slot_ids and min(slot_ids) >= 0 and self.source_gates:
            fields["slot_source_v0"] = np.stack([self.source_gates[i] for i in slot_ids], axis=-1)
        if slots > 1:
            h = -(p * p.clamp_min(1e-9).log()).sum(-1) / np.log(slots)
            fields["slot_entropy"] = cpu(h).transpose(0, 2, 1)
        for key in ("source_v0", "query_v0", "focal_scale", "semantic_gate"):
            value = to_heads(val.get(key), q, self.positions)
            if value is not None:
                fields[key] = value
        self.samples[loop].append(fields)

    def distribution(self):
        return {loop: {key: np.concatenate([batch[key] for batch in records])
                       for key in records[0]} for loop, records in self.samples.items()}


class RouteLoad:
    def __init__(self, positions, bucket):
        self.positions = positions
        self.bucket = bucket
        self.total = defaultdict(int)
        self.hist = defaultdict(int)

    def set_batch(self, ids):
        self.ids = ids
        self.freq = [self.bucket[x] for x in (
            ids[:, self.positions].cpu().numpy(), ids[:, self.positions + 1].cpu().numpy())]

    def __call__(self, event, loop, **val):
        if event != "route":
            return
        batch, length = self.ids.shape
        idx = val["idx"].view(batch, length, -1).index_select(1, self.positions).cpu().numpy()
        n_expert = val["probs"].shape[-1]
        regions = (self.positions.cpu().numpy() * 4 // length).clip(0, 3)
        for axis, bands in zip(("input", "target"), self.freq):
            for region in np.unique(regions):
                for band in np.unique(bands[:, regions == region]):
                    mask = (regions[None, :] == region) & (bands == band)
                    counts = np.bincount(idx[mask].reshape(-1), minlength=n_expert)
                    key = loop, axis, int(region), int(band)
                    self.total[key] += int(mask.sum())
                    for expert, count in enumerate(counts):
                        self.hist[(*key, expert)] += int(count)

    def rows(self, arm):
        for key, count in sorted(self.hist.items()):
            loop, axis, region, band, expert = key
            yield dict(arm=arm, loop=loop, axis=axis, position_quartile=region, bucket=band, expert=expert,
                       selected_tokens=count, queried_tokens=self.total[loop, axis, region, band])


class RouteCapture:
    def __init__(self, loop, position):
        self.loop = loop
        self.position = position
        self.samples = defaultdict(list)

    def __call__(self, event, loop, **val):
        if event != "route" or loop != self.loop:
            return
        batch, length, _ = val["h"].shape
        for key in ("h", "c", "idx", "probs", "weights", "output"):
            if val.get(key) is not None:
                shaped = val[key].reshape(batch, length, -1)
                self.samples[key].append(cpu(shaped[::2, self.position]))


def install_route_override(model, loop, pos, mode):
    def context(t, h, c):
        if t != loop or c is None:
            return c
        out = c.clone()
        if mode == "zero":
            out[::2, pos] = 0
        else:
            # Match identical final suffixes and absolute positions in different rows.
            out[::2, pos] = c[1::2, pos]
        return out

    def dispatch(t, h, probs, idx, weights):
        if t != loop:
            return idx, weights
        batch, length, _ = h.shape
        indices = (torch.arange(0, batch, 2, device=h.device) * length) + pos
        original = idx[indices]
        if probs.shape[-1] < 2 * idx.shape[-1]:
            raise ValueError("Expected at least twice top-k experts for an equal-count fully disjoint replacement")
        choices = probs[indices].clone().scatter_(-1, original, -torch.inf)
        updated = idx.clone()
        updated[indices] = choices.topk(idx.shape[-1], dim=-1).indices
        # Rank slots keep their original weights, so the intervention varies only expert identity.
        return updated, weights

    model.route_context_transform = context if mode in {"zero", "other_prefix"} else None
    model.route_topk_transform = dispatch if mode == "disjoint_next_best" else None
