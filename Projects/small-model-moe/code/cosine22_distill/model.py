"""Budget-aligned shallow A0 / deep shared-plus-fine student and exact distillation."""
from dataclasses import replace
from types import SimpleNamespace
import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from moe_baseline.model import Block, DenseAlignedMoE, Expert, MoeConfig, SparseMoE


class FinePool(SparseMoE):
    def __init__(self, base):
        super().__init__(replace(base, intermediate_size=512, num_experts=22, num_experts_per_tok=4))
        self.shared = Expert(replace(base, intermediate_size=1024))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.)))
        self.register_buffer("center", torch.zeros(base.hidden_size))
        self.register_buffer("center_sum", torch.zeros(base.hidden_size), persistent=False)
        self.register_buffer("pair_stats", torch.zeros(5), persistent=False)

    def route(self, x):
        unit = F.normalize((x - self.center).float(), dim=-1)
        score = F.linear(unit, F.normalize(self.router.weight.float(), dim=-1)).float() * self.log_scale.exp()
        selected = (score + self.load_bias).topk(self.top_k, dim=-1).indices
        return score.softmax(-1), selected, score.gather(-1, selected).softmax(-1)

    def forward(self, x, valid_mask):
        if self.training and self._collect_load and not self._recomputing:
            with torch.no_grad():
                rows = x.reshape(-1, x.shape[-1])
                mask = valid_mask.reshape(-1)
                self.center_sum.add_(rows[mask].sum(0, dtype=torch.float32))
                # Fixed pairs of valid token positions in each microbatch.
                a, b = rows[::64], rows[32::64]
                n = min(len(a), len(b))
                valid = mask[::64][:n] & mask[32::64][:n]
                a, b = a[:n][valid].float(), b[:n][valid].float()
                raw = F.cosine_similarity(a, b)
                centered = F.cosine_similarity(a-self.center, b-self.center)
                self.pair_stats.add_(torch.stack([valid.sum(), raw.sum(), raw.square().sum(),
                                                   centered.sum(), centered.square().sum()]))
        return self.shared(x) + super().forward(x, valid_mask)

    @torch.no_grad()
    def end_load_step(self, update_rate, process_group=None):
        report = super().end_load_step(update_rate, process_group)
        for buf in (self.center_sum, self.pair_stats):
            if dist.is_initialized():
                dist.all_reduce(buf, group=process_group)
        mean = self.center_sum / report["valid_tokens"]
        self.center.lerp_(mean, 1. if int(self.load_bias_updates) == 1 else .01)
        n, s1, s2, t1, t2 = self.pair_stats.tolist()
        if n:
            report.update(cosine_variance_raw=max(0., s2/n-(s1/n)**2),
                          cosine_variance_centered=max(0., t2/n-(t1/n)**2), cosine_pairs=int(n))
        shares = torch.tensor(report["load_fraction"], dtype=torch.float64)
        report.update(effective_experts=float((-(shares*shares.clamp_min(1e-30).log()).sum()).exp()),
                      load_cv=float(shares.std(unbiased=False)/shares.mean()), scale=float(self.log_scale.exp()))
        self.center_sum.zero_()
        self.pair_stats.zero_()
        return report


def token_losses(hidden, student_w, targets, teacher_h, teacher_w):
    logp = F.linear(hidden, student_w).float().log_softmax(-1)
    with torch.no_grad():
        logq = F.linear(teacher_h, teacher_w).float().log_softmax(-1)
    return F.nll_loss(logp, targets, reduction="sum"), F.kl_div(logp, logq, reduction="sum", log_target=True)


class Student(DenseAlignedMoE):
    def __init__(self, cfg):
        super().__init__(cfg)
        for layer in self.blocks[4:]:
            layer.moe = FinePool(cfg)
            layer.moe.apply(self._init)
        self.project = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        nn.init.eye_(self.project.weight)

    def budget(self):
        return self.parameter_counts()

    @torch.no_grad()
    def load_a0_initial(self, source):
        for name, target in self.state_dict().items():
            if name in source and target.shape == source[name].shape:
                target.copy_(source[name])
        for i, layer in enumerate(self.blocks[4:], 4):
            prefix = f"blocks.{i}.moe."
            for part in ("up", "gate", "down"):
                axis = 1 if part == "down" else 0
                pool = torch.cat([source[f"{prefix}experts.{j}.{part}.weight"] for j in range(8)], dim=axis)
                offset = 0
                for expert in [layer.moe.shared, *layer.moe.experts]:
                    param = getattr(expert, part).weight
                    width = param.shape[axis]
                    param.copy_(pool.narrow(axis, offset, width))
                    offset += width
                assert offset == pool.shape[axis]

    def forward(self, input_ids, target_ids=None, teacher=None, **kwargs):
        if teacher is None:
            return super().forward(input_ids, target_ids=target_ids, **kwargs)
        valid = target_ids.ne(-100)
        raw, normed = self.forward_features(input_ids, load_mask=valid)
        t_raw, t_norm, t_weight = teacher
        raw = raw[valid].float()
        target = t_raw[valid].float()
        # These centers affect only the auxiliary training loss.
        preds = self.project(raw - raw.mean(0)) if len(raw) else self.project(raw)
        rep = (1-F.cosine_similarity(preds.float(), target-target.mean(0), dim=-1)).sum() if len(raw) else preds.sum()
        h, th, y = normed[valid], t_norm[valid], target_ids[valid]
        ce = kl = normed.sum()*0.
        for a, b, labels in zip(h.split(self.config.ce_chunk_tokens), th.split(self.config.ce_chunk_tokens),
                                y.split(self.config.ce_chunk_tokens)):
            if len(labels):
                one, two = checkpoint(token_losses, a, self.output_weight, labels, b, t_weight, use_reentrant=False)
                ce, kl = ce+one, kl+two
        return SimpleNamespace(lm_loss_sum=ce, kl=kl, rep=rep, objective=.8*ce+.2*kl+.05*rep)


class Teacher:
    def __init__(self, path, device):
        from transformers import AutoModelForCausalLM
        self.net = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa").to(device).eval().requires_grad_(False)
        assert (len(self.net.model.layers), self.net.config.hidden_size, self.net.config.vocab_size)==(28,1024,151936)
        self.net.model.norm.register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        self.raw = args[0]

    @torch.no_grad()
    def __call__(self, ids):
        normed = self.net.model(input_ids=ids, use_cache=False).last_hidden_state
        raw, self.raw = self.raw, None
        return raw, normed, self.net.get_output_embeddings().weight
