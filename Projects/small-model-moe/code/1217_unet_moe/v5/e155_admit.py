"""Separate expert write amplitude from expert admission in native Top-2 routing."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from types import MethodType
from unittest.mock import patch

import torch
from torch.nn import functional as F

import e149_read as read
from per_layer import _apply_rotary
from pyramid import _disable_autocast


base, e99, engine, u = read.base, read.e99, read.engine, read.u
MODES = ('common', 'amplitude', 'admit', 'rank')
KIND = 'v5_e155_admit'


def options(head='beta', family='admit', *, mode='common', balance='aux', lb=.01,
            layers='all', strength=1.):
    if (head, family, balance, lb) != ('beta', 'admit', 'aux', .01):
        raise ValueError('E155 requires family admit, head beta and aux balance with lb=.01')
    if mode not in MODES or layers not in read.LAYERS or strength not in (0., 1.):
        raise ValueError('Invalid E155 mode, layer selection or strength')
    return dict(head=head, family=family, gate=dict(mode=mode, balance=balance, lb=lb,
                                                   layers=layers, strength=strength))


def routing(scores, admission, mode):
    """Return dispatch logits, dense mixture weights, selection loads and native aux."""
    experts = scores.shape[-1]
    dispatch = scores
    if mode in ('admit', 'rank'):
        dispatch = scores + (math.log(2.) - F.softplus(-2. * admission))
    probs = F.softmax(dispatch, dim=-1)
    mean_prob = probs.mean(dim=(0, 1))
    indices = torch.topk(dispatch, k=2, dim=-1, largest=True, sorted=False).indices
    mixture_logits = dispatch if mode == 'rank' else scores
    weights = F.softmax(mixture_logits.gather(-1, indices), dim=-1)
    if mode == 'common':
        weights = weights * (1. + admission.mean(dim=-1, keepdim=True).tanh())
    elif mode in ('amplitude', 'admit'):
        weights = weights * (1. + admission.gather(-1, indices).tanh())
    weights = torch.zeros_like(scores).scatter(-1, indices, weights)
    with torch.no_grad():
        selected = torch.zeros_like(dispatch)
        selected.scatter_(-1, indices, 1.)
        loads = selected.sum(dim=(0, 1)) / float(2 * scores.shape[0] * scores.shape[1])
    aux = float(experts) * (loads.detach() * mean_prob).sum()
    return dispatch, weights, loads, aux


def _make_forward(mode, strength):
    def forward(self, h, topk, balance_bias=None, v_source=None, local_mask=None,
                q_source=None, k_source=None, q_condition=None, rotary=None,
                route_need=None, scales=None):
        assert topk == 2 and balance_bias is None and rotary is not None
        assert v_source is local_mask is q_source is k_source is q_condition is route_need is scales is None
        assert self.content_path == 'native'
        batch, span, dim = h.shape
        heads, head_dim, experts = self.heads, self.head_dim, self.experts
        h_norm = self.norm1(h)
        q = self.attn.q_proj(h_norm)
        k = self.attn.k_proj(h_norm)
        v = self.attn.v_proj(h_norm)
        qh, kh, vh = (p.reshape(batch, span, heads, head_dim).transpose(1, 2) for p in (q, k, v))
        qh = _apply_rotary(qh, *rotary)
        kh = _apply_rotary(kh, *rotary)
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
        h = h + self.attn.o_proj(y.transpose(1, 2).reshape(batch, span, dim))

        x = self.norm2(h)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with _disable_autocast(x.device):
            router_x = x.to(dtype=dtype)
            scores = F.linear(router_x, self.router.weight.to(dtype=dtype))
            gate = self.e149_gate.to(dtype=dtype)
            admission = F.linear(router_x.detach(), gate[:, :-1], gate[:, -1]) * strength
            dispatch, weights, loads, aux = routing(scores, admission, mode)

        expanded = x.reshape(batch * span, dim).unsqueeze(0).expand(experts, -1, -1)
        hidden = F.gelu(torch.bmm(expanded, self.expert_w1))
        outputs = torch.bmm(hidden, self.expert_w2).transpose(0, 1).reshape(batch, span, experts, dim)
        mixed = (outputs * weights.to(dtype=outputs.dtype).unsqueeze(-1)).sum(dim=-2)
        return h + mixed, aux, loads, weights, dispatch, v

    return forward


def _install_hooks(layer, mode, strength):
    assert layer.experts == layer.heads
    layer.forward = MethodType(_make_forward(mode, strength), layer)


@contextmanager
def _admit_scope():
    with patch.object(read, 'options', options), patch.object(read, '_install_hooks', _install_hooks):
        yield


def load_checkpoint(path, *, sha256):
    """Restore the E155 policy, parent and gate AdamW clocks, and RNG."""
    with _admit_scope():
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot = base.snapshot_code
    gate = policy['gate']

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e155_admit.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    with _admit_scope(), patch.object(read, 'KIND', KIND), \
            patch.object(base, 'snapshot_code', snapshot), read.continuation_scope(policy, pilot):
        if gate['mode'] != 'common':
            yield
            return
        upstream_copy = e99.fork_copy

        def fork_copy(model, opt, spec, x, tail, perm):
            receipt = upstream_copy(model, opt, spec, x, tail, perm)
            dimension = len(receipt['gate_layers']) * (model.dim + 1) if gate['strength'] else 0
            return dict(receipt, effective_gate_parameters=dimension)

        with patch.object(e99, 'fork_copy', fork_copy):
            yield


def run(tag, *, parent='e70a2', stream_start=430000, lr=.0004, head='beta', mode='common',
        balance='aux', lb=.01, layers='all', strength=1., pilot=False):
    policy = options(head, mode=mode, balance=balance, lb=lb, layers=layers, strength=strength)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--head', choices=('beta',), default='beta')
    parser.add_argument('--mode', choices=MODES, default='common')
    parser.add_argument('--balance', choices=('aux',), default='aux')
    parser.add_argument('--lb', type=float, choices=(.01,), default=.01)
    parser.add_argument('--layers', choices=read.LAYERS, default='all')
    parser.add_argument('--strength', type=float, choices=(0., 1.), default=1.)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
