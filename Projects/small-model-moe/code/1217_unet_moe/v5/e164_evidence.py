"""Give the native E149o experts an additional rank-16 evidence input."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import e149_read as read
from per_layer import _apply_rotary
from pyramid import _disable_autocast


base, e99, engine, u = read.base, read.e99, read.engine, read.u
MODES = ('residual', 'local', 'read', 'merged', 'shared', 'detached', 'zero')
PARTS = {'late': (4, 5), 'early': (0, 1), 'all': tuple(range(6))}
RANK = 16
KIND = 'v5_e164_evidence'
_read_attach = read.attach
_read_hooks = read._install_hooks


def options(head='beta', family='evidence', *, mode='residual', balance='aux', lb=.01,
            layers='all', strength=1., part='late'):
    if (head, family, balance, lb, layers, strength) != ('beta', 'evidence', 'aux', .01, 'all', 1.):
        raise ValueError('E164 requires the full-strength E149 output gate at all layers with beta and aux .01')
    if mode not in MODES or part not in PARTS:
        raise ValueError('Invalid E164 evidence mode or layer partition')
    return dict(head=head, family=family, gate=dict(mode=mode, balance=balance, lb=lb,
                                                  layers=layers, strength=strength, part=part))


def compress(value):
    """Reduce contiguous channels within each head to its rank-16 feature slots."""
    channels = value.shape[-1] // RANK
    with _disable_autocast(value.device):
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        return value.to(dtype).unflatten(-1, (RANK, channels)).sum(dim=-1) / math.sqrt(channels)


def evidence_features(x, z, v, mode):
    if mode == 'merged':
        return compress(x)
    with _disable_autocast(z.device):
        dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        if mode == 'local':
            evidence = v.to(dtype)
        elif mode == 'read':
            evidence = z.to(dtype)
        else:
            evidence = z.to(dtype) - v.to(dtype)
        evidence = evidence * torch.rsqrt(evidence.square().mean(dim=-1, keepdim=True) + 1.e-5)
        features = compress(evidence)
    return features.detach() if mode == 'detached' else features


def add_evidence(preact, features, blocks, mode):
    flat = features.flatten(0, 1)
    if mode == 'shared':
        increment = (flat @ blocks[0]).unsqueeze(0)
    else:
        increment = torch.bmm(flat.unsqueeze(0).expand(blocks.shape[0], -1, -1), blocks)
    if mode == 'zero':
        increment = increment * 0.
    return preact + increment.to(preact.dtype)


def _make_forward(mode, strength):
    block_count = 1 if mode == 'shared' else 4

    def forward(self, h, topk, balance_bias=None, v_source=None, local_mask=None,
                q_source=None, k_source=None, q_condition=None, rotary=None,
                route_need=None, scales=None):
        assert topk == 2 and balance_bias is None and rotary is not None
        assert v_source is local_mask is q_source is k_source is q_condition is route_need is scales is None
        assert self.content_path == 'native'
        batch, span, dim = h.shape
        heads, head_dim, experts = self.heads, self.head_dim, self.experts
        h_norm = self.norm1(h)
        q, k, v = (proj(h_norm) for proj in (self.attn.q_proj, self.attn.k_proj, self.attn.v_proj))
        qh, kh, vh = (value.reshape(batch, span, heads, head_dim).transpose(1, 2) for value in (q, k, v))
        qh = _apply_rotary(qh, *rotary)
        kh = _apply_rotary(kh, *rotary)
        attended = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
        z = attended.transpose(1, 2).reshape(batch, span, dim)
        gate, block = self.e149_gate.split((dim + 1, self.e149_gate.shape[1] - dim - 1), dim=-1)
        gated = read.read_correction(h_norm, v, z, gate, mode='output', strength=strength)
        h = h + self.attn.o_proj(gated)
        x = self.norm2(h)

        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with _disable_autocast(x.device):
            scores = F.linear(x.to(dtype), self.router.weight.to(dtype))
            p_mean = F.softmax(scores, dim=-1).mean(dim=(0, 1))
            indices = torch.topk(scores, k=topk, dim=-1, largest=True, sorted=False).indices
            selected = scores.gather(-1, indices)
            weights = torch.zeros_like(scores).scatter(-1, indices, F.softmax(selected, dim=-1))
            with torch.no_grad():
                mask = torch.zeros_like(scores)
                mask.scatter_(-1, indices, 1.0)
                loads = mask.sum(dim=(0, 1)) / float(batch * span * topk)
            aux = float(experts) * (loads.detach() * p_mean).sum()

        expanded = x.reshape(batch * span, dim).unsqueeze(0).expand(experts, -1, -1)
        preact = torch.bmm(expanded, self.expert_w1)
        features = evidence_features(x, z, v, mode)
        blocks = block.reshape(block_count, RANK, self.expert_w1.shape[-1])
        hidden = F.gelu(add_evidence(preact, features, blocks, mode))
        outputs = torch.bmm(hidden, self.expert_w2).transpose(0, 1).reshape(batch, span, experts, dim)
        mixed = (outputs * weights.to(dtype=outputs.dtype).unsqueeze(-1)).sum(dim=-2)
        return h + mixed, aux, loads, weights, scores, v

    return forward


def attach(model, opt, policy):
    if (model.depth, model.heads, model.experts) != (6, 4, 4) or model.head_dim % RANK:
        raise ValueError('E164 requires six layers, four heads, four experts and head width divisible by 16')
    spec = policy['gate']
    selected = {model.layers[i] for i in PARTS[spec['part']]}
    forward = _make_forward(spec['mode'], spec['strength'])
    block_count = 1 if spec['mode'] == 'shared' else model.experts

    def install(layer, _mode, strength):
        if layer not in selected:
            _read_hooks(layer, 'output', strength)
            return
        # E149 reads the parameter after this callback to build its one extra AdamW group.
        size = block_count * RANK * layer.expert_w1.shape[-1]
        width = layer.dim + 1 + size // layer.heads
        layer.e149_gate = nn.Parameter(layer.e149_gate.new_zeros(layer.heads, width))
        layer.forward = MethodType(forward, layer)

    with patch.object(read, '_install_hooks', install):
        return _read_attach(model, opt, policy)


def parameter_receipt(model, policy):
    spec = policy['gate']
    gate = len(model.e149_layers) * model.heads * (model.dim + 1)
    allocated = sum(model.layers[i].e149_gate.numel() for i in model.e149_layers)
    evidence = allocated - gate
    mode = spec['mode']
    # Count the theoretical per-token support separately from dense execution.
    if mode == 'zero':
        active = 0
    elif mode == 'shared':
        active = evidence
    else:
        active = evidence * model.topk // model.experts
    return dict(evidence_layers=list(PARTS[spec['part']]), output_gate_parameters=gate,
                evidence_parameters=evidence, effective_evidence_parameters=active,
                evidence_matmul_parameters=evidence, gate_parameters=allocated,
                effective_gate_parameters=gate + active,
                total_parameters=sum(p.numel() for p in model.parameters()))


@contextmanager
def _evidence_scope():
    upstream_load = read._stage_load

    def restore(path, *, sha256):
        model, optimizer, saved = upstream_load(path, sha256=sha256)
        for gate in optimizer.param_groups[-1]['params']:
            slot = optimizer.state[gate]
            assert slot['exp_avg'].shape == slot['exp_avg_sq'].shape == gate.shape
        return model, optimizer, saved

    with patch.object(read, 'options', options), patch.object(read, 'attach', attach), \
            patch.object(read, '_stage_load', restore):
        yield


def load_checkpoint(path, *, sha256):
    """Restore the evidence layout using the E149 verifier and both optimizer clocks."""
    with _evidence_scope():
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot = base.snapshot_code

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e164_evidence.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    with _evidence_scope(), patch.object(read, 'KIND', KIND), \
            patch.object(base, 'snapshot_code', snapshot), read.continuation_scope(policy, pilot):
        upstream_copy = e99.fork_copy

        def fork_copy(model, opt, fork, x, tail, perm):
            receipt = upstream_copy(model, opt, fork, x, tail, perm)
            return {**receipt, **parameter_receipt(model, policy)}

        with patch.object(e99, 'fork_copy', fork_copy):
            yield


def run(tag, *, mode='residual', part='late', parent='e70a2', stream_start=430000, lr=.0004, pilot=False):
    policy = options(mode=mode, part=part)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', choices=MODES, default='residual')
    parser.add_argument('--part', choices=PARTS, default='late')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
