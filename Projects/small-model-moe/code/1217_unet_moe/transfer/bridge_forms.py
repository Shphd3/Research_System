"""Isolate three changes to the compact SS3 prediction and write paths."""
import torch
from torch import nn
import torch.nn.functional as F

from compact import Compact
from metric_write import Projection
from ss_likelihood import expert, normalise

BASE_ARM = 'cap_cuv_5'
DIRECT_SCALES = {'direct1_cuv_5': 1, 'direct8_cuv_5': 8, 'direct32_cuv_5': 32}


def transition_probabilities(raw):
    return (raw / raw.std(-1, keepdim=True, unbiased=False).clamp_min(1.)).softmax(-1)


class _Bridge(Compact):
    def __init__(self, arm):
        super().__init__(BASE_ARM)
        self.arm = arm

    def backbone(self, prefix, name):
        bank = self.bank
        x = normalise(self.read(prefix))
        z = normalise(self.words(name))
        scores = bank.router(z).reshape(-1, 2, 4)
        gate = torch.sigmoid(1 + 2 * bank.refine(z))
        scaled = 4 * scores
        soft = F.softmax(2 * scaled / scaled.std(-1, keepdim=True, unbiased=False).clamp_min(2.), -1)
        hard = torch.zeros_like(soft).scatter_(2, scores.argmax(-1, keepdim=True), 1.)
        loads = hard.mean(0)
        penalty = 4 * (loads * soft.mean(0)).sum(-1)
        first = self.pred(normalise(x + expert(x, bank.w1[:4], bank.w2[:4]))).softmax(-1)
        rewrite = self.rewrite()

        def path(route):
            f = (route[:, 0, :, None] * first.transpose(0, 1)).sum(1)
            changed = rewrite(f).transpose(0, 1)
            mixture = gate[:, :, None] * f[:, None] + (1. - gate[:, :, None]) * changed
            return (route[:, 1, :, None] * mixture).sum(1).clamp_min(1e-10).log()

        out = dict(logits=path(soft), weights=.5 * hard.flatten(1), aux=penalty.mean(),
                   loads=.5 * loads.flatten())
        if not self.training:
            out.update(hard_logits=path(hard), soft_routes=soft.flatten(1),
                       direct=(gate * soft[:, 1]).sum(-1))
        return out

    def bridge_budget(self, *, second_mac, selected_second_mac, embedding_mac, mlps, selected_mlps):
        bank = self.bank
        width = bank.hidden
        prefix = self.read.weight.numel() + bank.router.weight.numel() + bank.refine.weight.numel()
        pred = self.pred.weight.numel()
        first_mac = bank.w1[0].numel() + bank.w2[0].numel() + pred
        fast = self.private.numel() + self.pred.out_features * self.h
        dense = prefix + 4 * (first_mac + second_mac) + 2 * 4 * self.pred.out_features + embedding_mac
        hard = prefix + first_mac + selected_second_mac + embedding_mac
        total = sum(parameter.numel() for parameter in self.parameters())
        widths = [32 if key == 'context' else self.v for key in self.sides]
        return dict(total=total, trainable=total, linear_mac_if_sparse=hard + fast,
                    linear_mac_executed=dense + fast, activated_hidden=selected_mlps * width,
                    count=8, router_mac=prefix - self.read.weight.numel(), cached_soft_mac=dense + fast,
                    training_batch=128, active_train_width=mlps * width, joint_features=32 * self.v,
                    full_features=32 * self.v, coarse_teacher=dense,
                    elementwise_products_excluded=32 * self.v, fast_params=self.private.numel(),
                    metric_mac_per_train_example=sum(2 * q * q + 28 * q**3 // 128 for q in widths),
                    metric_optimizer_scalars=sum(q * q for q in widths),
                    training_state_scalars=1025 + self.v**2)


class Embed(_Bridge):
    def rewrite(self):
        basis = normalise(self.pred.weight.detach())
        bank = self.bank

        def apply(f):
            raw = self.pred(expert(f @ basis, bank.w1[4:], bank.w2[4:]))
            return transition_probabilities(raw)

        return apply

    def budget(self):
        bank = self.bank
        second = bank.w1[4].numel() + bank.w2[4].numel() + self.pred.weight.numel()
        return self.bridge_budget(second_mac=second, selected_second_mac=second,
                                  embedding_mac=self.pred.weight.numel(), mlps=8, selected_mlps=2)


class Direct(_Bridge):
    def __init__(self, arm):
        super().__init__(arm)
        self.scale = DIRECT_SCALES[arm]
        bank = self.bank
        with torch.no_grad():
            basis = normalise(self.pred.weight.detach())
            raw = self.pred(expert(basis, bank.w1[4:], bank.w2[4:]))
            self.table = nn.Parameter(raw / self.scale)
            bank.w1 = nn.Parameter(bank.w1[:4].clone())
            bank.w2 = nn.Parameter(bank.w2[:4].clone())

    def rewrite(self):
        matrix = transition_probabilities(self.scale * self.table)
        return lambda f: f[None] @ matrix

    def budget(self):
        second = self.table[0].numel()
        return self.bridge_budget(second_mac=second, selected_second_mac=second,
                                  embedding_mac=0, mlps=4, selected_mlps=1)


def reflect_write(read, write):
    squared = (read * read).sum(1, keepdim=True)
    nonzero = squared != 0
    denominator = torch.where(nonzero, squared, 1.)
    component = (read * write).sum(1, keepdim=True) / denominator
    return torch.where(nonzero, 2 * component * read - write, 0.)


class Mirror(Compact):
    def __init__(self, arm):
        super().__init__(BASE_ARM)
        self.arm = arm

    def budget(self):
        budget = super().budget()
        budget['reflection_dot_macs_per_train_example'] = 2 * self.private.shape[0]
        return budget

    def forward(self, prefix, name):
        if not self.training:
            return super().forward(prefix, name)
        out = self.backbone(prefix, name)
        x = F.normalize(prefix.detach()[:, :self.v], dim=1)
        z = F.normalize(self.words(name).detach()[:, :32], dim=1)
        read = self.combine(z, x)
        write = self.combine(self.update(z, 'context'), self.update(x, 'evidence'))
        self.examples.add_(read.shape[0])
        hidden = Projection.apply(read, reflect_write(read, write), self.private)
        corr = hidden @ F.normalize(self.pred.weight.detach()[:, :self.h], dim=1).T
        out['coarse'] = out['logits']
        p = out['coarse'].detach().exp()
        out['logits'] = ((1 - self.smooth) * p + self.smooth / p.shape[-1]).log() + corr
        return out


FORMS = {'embed_cuv_5': Embed, 'mirror_cuv_5': Mirror, **dict.fromkeys(DIRECT_SCALES, Direct)}


def build(arm):
    return FORMS[arm](arm)
