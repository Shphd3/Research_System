"""Single-device continuation from the native A0 500M token milestone.

The caller owns asset verification, device setup, and checkpoint publication.
Pass the parsed reference and batch history to open_core or preflight.
"""
from dataclasses import dataclass
import math
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from e62_model import RecallMoE, RULES


START_STEP, START_TOKENS = 1908, 500_000_000
LAST_STEP, LAST_TOKENS = 3816, 1_000_000_000
WORLD, LANE_ROWS, SPAN = 4, 32, 2048
GLOBAL_BATCH = WORLD * LANE_ROWS * SPAN
GATE_LR = .0003


@dataclass
class Batch:
    micros: list
    ids: list
    count: int
    mask_sha256: str
    ids_sha256: str
    first_id: int
    last_id: int
    reference_lr: float
    reference_loss: float


def checked_batch(streams, micro, limit, tokens, expected, json_digest):
    """Materialize one update on CPU, in reference rank then sample order."""
    from moe_baseline.data_stream import global_fingerprint

    signature, reference_count, cumulative, lr, reference_loss, ids_sha = expected
    micros, ids = [], []
    assert len(streams) == WORLD and micro in (2, 4, 8)
    for stream in streams:
        lane, lane_ids = stream.batches(micro, limit)
        assert len(lane_ids) == LANE_ROWS and len(lane) == LANE_ROWS // micro
        for x, y in lane:
            assert x.shape == y.shape == (micro, SPAN)
        micros.extend(lane)
        ids.append(lane_ids)
    assert len({sample for lane in ids for sample in lane}) == WORLD * LANE_ROWS
    mask = torch.cat([y.ne(-100) for _, y in micros])
    counted = sum(y.numel() - int(y.eq(-100).sum()) for _, y in micros)
    fingerprint, low, high, eligible = global_fingerprint(ids, mask.numpy())
    digest = json_digest(ids)
    assert counted == eligible == limit == reference_count and tokens + counted == cumulative
    assert fingerprint == signature and digest == ids_sha
    assert math.isfinite(lr) and lr >= 0 and math.isfinite(reference_loss) and reference_loss > 0
    return Batch(micros, ids, counted, fingerprint, digest, low, high, lr, reference_loss)


def check_cursor(step, tokens, states, history):
    assert START_STEP <= step <= LAST_STEP and len(states) == WORLD
    assert tokens == history[step - 1][2]
    if step == START_STEP:
        assert tokens == START_TOKENS
    if step == LAST_STEP:
        assert tokens == LAST_TOKENS
    for rank, state in enumerate(states):
        assert (state['reference_rank'], state['epoch'], state['updates_in_epoch']) == (rank, 0, step)


class Replay:
    def __init__(self, cfg, history, micro, json_digest, step, tokens, states):
        from dense_sae.data import BinaryTokenDataset

        assert (cfg['world_size'], cfg['reference_world_size'], cfg['reference_sequences_per_lane_per_update'],
                cfg['global_valid_tokens_per_update']) == (WORLD, WORLD, LANE_ROWS, GLOBAL_BATCH)
        assert micro in (2, 4, 8) and len(history) >= LAST_STEP
        self.cfg, self.history, self.micro, self.json_digest = cfg, history, micro, json_digest
        self.dataset = BinaryTokenDataset(cfg['data_dir'], SPAN, max_tokens=cfg['unique_data_tokens'])
        self.restore(step, tokens, states)

    def restore(self, step, tokens, states):
        from moe_baseline.data_stream import DenseReferenceStream

        check_cursor(step, tokens, states, self.history)
        streams = [DenseReferenceStream(self.dataset, self.cfg, rank, state['updates_in_epoch'], state['epoch'])
                   for rank, state in enumerate(states)]
        assert [stream.state() for stream in streams] == states
        self.streams = streams

    def states(self):
        return [stream.state() for stream in self.streams]

    def take(self, step, tokens):
        from moe_baseline.token_policy import next_token_limit

        assert START_STEP <= step < LAST_STEP
        assert all((stream.epoch, stream.progress) == (0, step) for stream in self.streams)
        limit = next_token_limit(tokens, self.cfg['target_tokens'], self.cfg['milestone_tokens'], GLOBAL_BATCH)
        return checked_batch(self.streams, self.micro, limit, tokens, self.history[step], self.json_digest)


def read_milestone(reference, state_path, history, json_digest):
    cfg = reference['config']
    assert json_digest(cfg) == reference['contract_sha256']
    saved = torch.load(state_path, map_location='cpu', weights_only=False, mmap=True)
    assert (saved['optimizer_step'], saved['tokens_seen'], saved['epoch'], saved['batch_in_epoch']) == (
        START_STEP, START_TOKENS, 0, START_STEP)
    extra = saved['extra_training_state']
    assert extra['training_contract_sha256'] == reference['contract_sha256']
    assert extra['model_config'] == cfg['model'] and extra['initial_identity'] == reference['initial_identity']
    assert extra['load_bias_rate'] == cfg['model']['load_bias_update_rate']
    assert extra['global_valid_tokens_per_update'] == GLOBAL_BATCH and extra['data_order'] == cfg['data_order']
    check_cursor(START_STEP, START_TOKENS, extra['lane_states'], history)
    return saved


def preflight(reference, state_path, history, stop_step, *, micro=4):
    """Yield (completed step, Batch) through stop_step, using CPU data and no model.

    The LR in Batch is the historical reference. The live scheduler is checked by Core.update.
    """
    from moe_baseline.train import json_digest

    assert START_STEP < stop_step <= LAST_STEP
    saved = read_milestone(reference, state_path, history, json_digest)
    states = saved['extra_training_state']['lane_states']
    del saved
    replay = Replay(reference['config'], history, micro, json_digest, START_STEP, START_TOKENS, states)
    tokens = START_TOKENS
    for step in range(START_STEP, stop_step):
        batch = replay.take(step, tokens)
        tokens += batch.count
        yield step + 1, batch


def check_optimizer_state(model, optimizer, scheduler, cfg, step, history):
    assert all(int(block.moe.load_bias_updates) == step and torch.isfinite(block.moe.load_bias).all()
               for block in model.blocks)
    base = [p for name, p in model.named_parameters() if not name.startswith('gates.')]
    assert len(optimizer.param_groups) == 2
    assert len(optimizer.state) == len(base) and set(optimizer.state) == set(base)
    for group, params, decay in zip(optimizer.param_groups,
                                   ([p for p in base if p.ndim >= 2], [p for p in base if p.ndim < 2]),
                                   (cfg['weight_decay'], 0.), strict=True):
        assert [id(p) for p in group['params']] == [id(p) for p in params]
        assert group['weight_decay'] == decay and group['betas'] == tuple(cfg['betas'])
        assert group['eps'] == cfg['epsilon'] and group['fused'] == cfg['fused_optimizer']
        assert all(optimizer.state[p]['step'].item() == step for p in params)
    rates = [g['lr'] for g in optimizer.param_groups]
    assert scheduler.last_epoch == step and rates == scheduler.get_last_lr()
    assert scheduler.base_lrs == [cfg['learning_rate']] * 2
    expected_lr = cfg['learning_rate'] * min(1., step / cfg['warmup_steps'])
    assert all(math.isclose(rate, expected_lr, rel_tol=0., abs_tol=1e-12) for rate in rates)
    if step < LAST_STEP:
        assert math.isclose(rates[0], history[step][3], rel_tol=0., abs_tol=1e-12)


def capture_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    assert (state['torch_cuda'] is not None) == (device.type == 'cuda')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['torch_cuda'], device)


def cpu_snapshot(value):
    if torch.is_tensor(value):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_snapshot(item) for item in value)
    return value


def update_model(model, optimizer, gate_optimizer, scheduler, batch, step):
    """Execute a verified update. All microbatches share the global target denominator."""
    assert model.training
    device = model.embed.weight.device
    cuda = device.type == 'cuda'
    lr = optimizer.param_groups[0]['lr']
    assert math.isclose(lr, batch.reference_lr, rel_tol=0., abs_tol=1e-12)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = monotonic()
    optimizer.zero_grad(set_to_none=True)
    gates = list(model.gates.parameters())
    if gate_optimizer is not None:
        gate_optimizer.zero_grad(set_to_none=True)
    before_gates = [p.detach().clone() for p in gates]
    router = model.blocks[0].moe.router.weight
    before_router = router.detach().clone()
    model.begin_load_step()
    summed = torch.zeros((), dtype=torch.float64, device=device)
    counted = torch.zeros((), dtype=torch.long, device=device)
    for x, y in batch.micros:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            out = model(input_ids=x.to(device), target_ids=y.to(device))
            loss = out.lm_loss_sum / batch.count
        assert torch.isfinite(loss), 'Nonfinite LM loss'
        loss.backward()
        summed += out.lm_loss_sum.detach().double()
        counted += out.lm_tokens
    assert int(counted) == batch.count
    qkv = {name: [float(getattr(block.attn, name).weight.grad.detach().float().norm()) for block in model.blocks]
           for name in ('q', 'k', 'v')}
    router_norms = [float(block.moe.router.weight.grad.detach().float().norm()) for block in model.blocks]
    gate_norms = [float(torch.stack([p.grad.detach().float().norm() for p in gate.parameters()]).norm())
                  for gate in model.gates]
    assert all(math.isfinite(norm) and norm > 0 for norm in (*router_norms, *gate_norms, *qkv['q'], *qkv['k'], *qkv['v']))
    base = [p for group in optimizer.param_groups for p in group['params']]
    norm = float(torch.nn.utils.clip_grad_norm_(base, 1., error_if_nonfinite=True))
    gate_norm = float(torch.nn.utils.clip_grad_norm_(gates, 1., error_if_nonfinite=True)) if gates else None
    optimizer.step()
    scheduler.step()
    if gate_optimizer is not None:
        gate_optimizer.step()
    layers = list(model.end_load_step().values())
    k = model.config.num_experts_per_tok
    assert all(row['valid_tokens'] == batch.count and row['assignments'] == k * batch.count
               and row['bias_updates'] == step + 1 and row['dropped_assignments'] == 0 for row in layers)
    change = float((router.detach() - before_router).abs().max())
    gate_change = max(float((p.detach() - before).abs().max())
                      for p, before in zip(gates, before_gates, strict=True)) if gates else None
    assert math.isfinite(change) and (change > 0 if lr else change == 0.)
    if gates:
        assert math.isfinite(gate_change) and gate_change > 0
    value = float(summed / batch.count)
    assert math.isfinite(value)
    if cuda:
        torch.cuda.synchronize(device)
    seconds = monotonic() - started
    return dict(lm_loss=value, total_loss=value, learning_rate=lr, learning_rate_next=optimizer.param_groups[0]['lr'],
                gradient_norm=norm, gate_gradient_norm=gate_norm, router_gradient_norms=router_norms,
                query_gradient_norms=qkv['q'], key_gradient_norms=qkv['k'], value_gradient_norms=qkv['v'],
                gate_gradient_norms=gate_norms, router_parameter_max_change=change, gate_parameter_max_change=gate_change,
                zero_gate_start=(bool(gates) and all(not before.count_nonzero() for before in before_gates))
                if step == START_STEP else None,
                layers=layers, step_seconds=seconds, valid_tokens_per_second=batch.count / seconds,
                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None)


class Core:
    """Caller-facing update and in-memory state at completed optimizer boundaries."""

    def __init__(self, model, optimizer, scheduler, gate_optimizer, replay, binding):
        self.model, self.optimizer, self.scheduler, self.gate_optimizer = model, optimizer, scheduler, gate_optimizer
        self.replay, self.binding = replay, binding
        self.step, self.tokens, self.elapsed = START_STEP, START_TOKENS, 0.

    def update(self):
        batch = self.replay.take(self.step, self.tokens)
        row = update_model(self.model, self.optimizer, self.gate_optimizer, self.scheduler, batch, self.step)
        self.step += 1
        self.tokens += batch.count
        self.elapsed += row['step_seconds']
        return dict(**row, optimizer_step=self.step, tokens_seen=self.tokens, elapsed_seconds=self.elapsed,
                    effective_tokens_per_update=batch.count, global_eligible_tokens=batch.count,
                    global_sample_ids=batch.ids, global_sample_id_sha256=batch.ids_sha256,
                    global_sample_mask_sha256=batch.mask_sha256, global_sample_index_min=batch.first_id,
                    global_sample_index_max=batch.last_id, original_a0=batch.reference_loss)

    def state_dict(self):
        assert all(not block.moe._collect_load for block in self.model.blocks)
        return cpu_snapshot(dict(binding=self.binding, rule=self.model.rule, optimizer_step=self.step,
                                 tokens_seen=self.tokens, elapsed_seconds=self.elapsed, lane_states=self.replay.states(),
                                 model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                                 scheduler=self.scheduler.state_dict(),
                                 gate_optimizer=None if self.gate_optimizer is None else self.gate_optimizer.state_dict(),
                                 rng=capture_rng(self.model.embed.weight.device)))

    def load_state_dict(self, saved):
        assert saved['binding'] == self.binding and saved['rule'] == self.model.rule
        assert (saved['gate_optimizer'] is None) == (self.gate_optimizer is None)
        step, tokens = saved['optimizer_step'], saved['tokens_seen']
        self.replay.restore(step, tokens, saved['lane_states'])
        self.model.load_state_dict(saved['model'], strict=True)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.scheduler.load_state_dict(saved['scheduler'])
        check_optimizer_state(self.model, self.optimizer, self.scheduler, self.replay.cfg, step, self.replay.history)
        if self.gate_optimizer is not None:
            self.gate_optimizer.load_state_dict(saved['gate_optimizer'])
            group, = self.gate_optimizer.param_groups
            assert group['lr'] == GATE_LR and group['weight_decay'] == 0.
            assert group['betas'] == tuple(self.replay.cfg['betas']) and group['eps'] == self.replay.cfg['epsilon']
            params = set(self.model.gates.parameters())
            assert set(group['params']) == params
            assert set(self.gate_optimizer.state) == (params if step > START_STEP else set())
            assert all(state['step'].item() == step - START_STEP for state in self.gate_optimizer.state.values())
        restore_rng(saved['rng'], self.model.embed.weight.device)
        self.step, self.tokens, self.elapsed = step, tokens, saved['elapsed_seconds']


def open_core(reference, state_path, history, *, rule, contract_sha256, device, micro=4, ce_chunk_tokens=512,
              resume=None):
    """Open a branch from a verified reference and milestone. Resume is a Core.state_dict payload.

    The caller supplies the branch contract hash and a CPU or CUDA device.
    The reference config is preserved. The execution differences are recorded in Core.binding.
    """
    from moe_baseline.train import json_digest, optimizer, seed_all

    assert rule in RULES and ce_chunk_tokens > 0
    cfg = reference['config']
    saved = read_milestone(reference, state_path, history, json_digest)
    device = torch.device(device)
    binding = dict(training_contract_sha256=reference['contract_sha256'], branch_contract_sha256=contract_sha256,
                   reference_sha256=json_digest(reference), history_sha256=json_digest(history), micro=micro,
                   execution=dict(gradient_checkpointing=True, ce_chunk_tokens=ce_chunk_tokens))
    if resume is not None:
        assert resume['binding'] == binding and resume['rule'] == rule
    replay = Replay(cfg, history, micro, json_digest, START_STEP, START_TOKENS,
                    saved['extra_training_state']['lane_states'])
    seed_all(cfg['seed'])
    model = RecallMoE(cfg['model'])
    assert model.parameter_counts() == reference['parameters'] == reference['initial_identity']['parameters']
    assert model.parameter_counts()['total'] == 507_988_992
    model.load_state_dict(saved['model'], strict=True)
    model.config.gradient_checkpointing = True
    model.config.ce_chunk_tokens = ce_chunk_tokens
    model.to(device)
    opt, sched = optimizer(model, cfg)
    assert len(saved['optimizer']['param_groups']) == 2
    slots = [slot for group in saved['optimizer']['param_groups'] for slot in group['params']]
    assert len(slots) == len(set(slots)) == len(tuple(model.parameters()))
    assert set(slots) == set(saved['optimizer']['state'])
    opt.load_state_dict(saved['optimizer'])
    sched.load_state_dict(saved['scheduler'])
    check_optimizer_state(model, opt, sched, cfg, START_STEP, history)
    del saved
    model.enable_recall(rule)
    gates = torch.optim.AdamW(model.gates.parameters(), lr=GATE_LR, betas=tuple(cfg['betas']),
                              eps=cfg['epsilon'], weight_decay=0., fused=cfg['fused_optimizer']) if model.gates else None
    core = Core(model, opt, sched, gates, replay, binding)
    if resume is not None:
        core.load_state_dict(resume)
    return core


def position_nll(hidden, output_weight, targets, chunk_tokens):
    """Compute full-vocabulary CE on already aligned targets without a full logits tensor."""
    rows = hidden.flatten(0, 1)
    flat = targets.flatten()
    return torch.cat([F.cross_entropy(F.linear(x, output_weight).float(), y, reduction='none')
                      for x, y in zip(rows.split(chunk_tokens), flat.split(chunk_tokens), strict=True)]).view_as(targets)


@torch.no_grad()
def evaluate(model, raw, ids, *, batch_size=2, chunk_tokens=128):
    """Read selected A0 eval rows in caller order. Pass arange(1024) for the full panel."""
    assert raw.shape == (1024 * SPAN + 1,) and ids.ndim == 1
    assert np.issubdtype(ids.dtype, np.integer) and ((0 <= ids) & (ids < 1024)).all()
    assert batch_size in (1, 2)
    device = model.embed.weight.device
    was = model.training
    before = [(block.moe.load_bias.clone(), block.moe.load_bias_updates.clone()) for block in model.blocks]
    losses = np.empty((len(ids), SPAN), dtype=np.float32)
    offsets = np.arange(SPAN)
    model.eval()
    try:
        for start in range(0, len(ids), batch_size):
            positions = ids[start:start + batch_size, None] * SPAN + offsets
            x = torch.as_tensor(raw[positions], device=device, dtype=torch.long)
            y = torch.as_tensor(raw[positions + 1], device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                _, hidden = model.forward_features(x)
                loss = position_nll(hidden, model.output_weight, y, chunk_tokens)
            losses[start:start + len(x)] = loss.cpu().numpy()
        assert np.isfinite(losses).all() and (losses >= 0).all()
        assert all(torch.equal(bias, block.moe.load_bias) and torch.equal(count, block.moe.load_bias_updates)
                   for (bias, count), block in zip(before, model.blocks, strict=True))
    finally:
        model.train(was)
    return losses
