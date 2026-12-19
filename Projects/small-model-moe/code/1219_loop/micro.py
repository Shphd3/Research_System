"""Train d64 V6 controls, including a fusion gate restricted to both ends."""

from functools import partial

import torch

import model
import train


ARMS = ("v6", "latest", "ends", "full")


def model_config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = model.model_config("v6")
    cfg.update(d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
               n_routed=8, d_expert=96, top_k=3, d_shared=48, og_rank=8)
    return cfg


def keep_end_sources(logits, kv_heads):
    by_head = logits.unflatten(-1, (kv_heads, -1))
    sources = by_head.shape[-1]
    if sources == 2:
        return logits
    index = torch.arange(sources, device=logits.device)
    middle = (index > 0) & (index < sources - 1)
    return by_head.masked_fill(middle, -torch.inf).flatten(-2)


def mask_slot_gate(_module, _inputs, logits, *, kv_heads):
    return keep_end_sources(logits, kv_heads)


def build_model(arm, cfg=None):
    if arm not in ARMS:
        raise ValueError(arm)
    if cfg is None:
        cfg = model_config(arm)
    net = model.build_model("v6" if arm == "ends" else arm, cfg)
    if arm == "ends":
        hook = partial(mask_slot_gate, kv_heads=net.hkv)
        for gate in net.slot_gates:
            gate.register_forward_hook(hook)
    return net


def main():
    original = train.ARMS, train.build_model, train.model_config
    train.ARMS, train.build_model, train.model_config = ARMS, build_model, model_config
    try:
        train.main()
    finally:
        train.ARMS, train.build_model, train.model_config = original


if __name__ == "__main__":
    main()
