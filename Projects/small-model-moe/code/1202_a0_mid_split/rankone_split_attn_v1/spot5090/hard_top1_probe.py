"""Measure task-only hard routing on real prefix tokens without changing the update."""
import math
import torch
import torch.distributed as dist


def measure(model, ids, targets, gate_step, actual_step):
    groups = {}
    routes = {}
    handles = []
    for layer_id, block in enumerate(model.layers):
        if not hasattr(block, "self_attn"):
            continue
        bank = block.self_attn.experts
        def capture(router, inputs, result, layer=layer_id):
            weights, selected, _ = result
            if selected is None or not torch.equal(weights.detach(), selected.to(weights.dtype)):
                raise RuntimeError(f"Layer {layer} did not execute exact hard Top-1")
            if not bool((selected.sum(-1) == 1).all()):
                raise RuntimeError(f"Multiple routes at layer {layer}")
            routes[layer] = selected.detach().sum((0, 1)).cpu().tolist()
        handles.append(bank.router.register_forward_hook(capture))
        groups[layer_id] = {"router_down": [bank.router.down.weight], "router_up": [bank.router.up.weight],
                            "q_leaf_B": [leaf.b for leaf in bank.q_leaves],
                            "o_leaf_B": [leaf.b for leaf in bank.o_leaves]}
    params = [p for layer in groups.values() for tensors in layer.values() for p in tensors]
    try:
        model.eval()
        with torch.autocast("cuda",torch.bfloat16):
            ce, count, *_ = model(ids[:1,:128],targets[:1,:128],gate_step)
        grads = iter(torch.autograd.grad(ce/count,params,allow_unused=True))
        rows = {}
        for layer, fields in groups.items():
            norms = {}
            for field,tensors in fields.items():
                values=[next(grads) for _ in tensors]
                norms[field]=[float(v.detach().float().norm()) if v is not None else 0.0 for v in values]
            rows[layer] = dict(selected_tokens=routes[layer],gradient_norms=norms)
        # One independent real prefix per rank. Keep the rank-level evidence.
        local=dict(rank=dist.get_rank(),valid_tokens=int(count),mean_ce=float(ce.detach()/count),layers=rows)
        items=[None]*dist.get_world_size()
        dist.all_gather_object(items,local)
        for i in items:
            for layer,row in i["layers"].items():
                g=row["gradient_norms"]
                for values in g.values():
                    if not all(math.isfinite(v) for v in values) or max(values)<=0:
                        raise FloatingPointError(f"Hard task-gradient missing on rank {i['rank']} layer {layer}: {row}")
                for leaf,n in enumerate(row["selected_tokens"]):
                    if n==0 and any(g[k][leaf]!=0 for k in ("q_leaf_B","o_leaf_B")):
                        raise ValueError(f"Unselected leaf received task gradient on rank {i['rank']} layer {layer}")
        return {"event":"hard_top1_task_probe","at_update":actual_step,"routing_step_zero_based":gate_step,
                "mode":"scheduled" if gate_step==actual_step-1 else "forced_diagnostic",
                "loss":"next-token CE only","status":"PASS","rows":items}
    finally:
        model.train()
        for h in handles:h.remove()
