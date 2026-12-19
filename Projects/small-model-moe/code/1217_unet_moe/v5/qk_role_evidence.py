"""Learn static anonymous-token evidence from the old public prediction."""
from time import perf_counter

import torch
from torch.nn import functional as F

import qk_data as data
import qk_rows


QUERY_COLUMNS = (40, 37, 42, 43)
CALIBRATION_BATCHES = 16
SEED_OFFSET = 121826
STD_FLOOR = 1e-6
STATISTICS = ('sal', 'freq', 'echo')
FEATURES = {
    'proof_sal_echo': ('sal', 'echo'),
    'proof_freq_echo': ('freq', 'echo'),
    'proof_perm_echo': ('perm', 'echo'),
    'proof_sal_freq': ('sal', 'freq'),
    'proof_sal_only': ('sal', 'zero'),
    'proof_echo_only': ('echo', 'zero'),
    'gate_sal_echo': ('sal', 'echo'),
    'gate_freq_echo': ('freq', 'echo'),
    'gate_perm_echo': ('perm', 'echo'),
}
GATES = tuple(mode for mode in FEATURES if mode.startswith('gate_'))


def query_ids(x):
    return torch.stack(tuple(x[..., col] for col in QUERY_COLUMNS), dim=-1)


def variant_logits(base, x):
    """Run the original and four single-component deletions in one batch."""
    packed = qk_rows.pack_rows(x, 'rows')
    h0 = base.tok_emb(packed) + base.pos_emb[:packed.shape[1]].unsqueeze(0)
    components = F.embedding(query_ids(x), base.tok_emb.weight)
    variants = h0.unsqueeze(0).expand(5, -1, -1, -1).clone()
    variants[1:, :, -1] -= components.transpose(0, 1) / 2
    h = variants.flatten(0, 1)
    for layer in base.layers:
        h = layer(h, base.topk, None)[0]
    return base.lm_head(base.final_norm(h[:, -1])).unflatten(0, (5, len(x)))


@torch.no_grad()
def calibrate(base, training_x, seed):
    """Fit once from the first 16 warm batches of visible inputs alone."""
    warm = training_x[:CALIBRATION_BATCHES]
    assert warm.shape == (CALIBRATION_BATCHES, data.BATCH, 45)
    assert base.layout == 'rows' and base.tok_emb.weight.dtype == torch.float32
    device = base.tok_emb.weight.device
    base.eval()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = perf_counter()
    count = torch.zeros(base.vocab, dtype=torch.long)
    sums = torch.zeros(base.vocab, 2, dtype=torch.float64)
    with torch.autocast(device.type, enabled=False):
        for index, batch in enumerate(warm):
            x = batch.to(device)
            logits = variant_logits(base, x)
            if index == 0:
                torch.testing.assert_close(logits[0], base(x, last=True)['logits'], atol=1e-5, rtol=1e-5)
            logp = logits.log_softmax(-1)
            original = logp[0]
            salience = (original.exp() * (original - logp[1:])).sum(-1).T
            ids = query_ids(x)
            fields = torch.cat(data.records(x), dim=-1)
            echo = (ids.unsqueeze(-1) == fields.unsqueeze(1)).any(-1)
            flat_ids = ids.flatten().cpu()
            count += torch.bincount(flat_ids, minlength=base.vocab)
            sums.index_add_(0, flat_ids, torch.stack((salience, echo), dim=-1).reshape(-1, 2).double().cpu())
    present = count.nonzero(as_tuple=True)[0]
    raw = torch.zeros(base.vocab, len(STATISTICS), dtype=torch.float64)
    observed = count[present].double()
    raw[present, 0] = sums[present, 0] / observed
    raw[present, 1] = observed.log()
    raw[present, 2] = sums[present, 1] / observed
    values = raw[present]
    standardized = torch.zeros_like(raw, dtype=torch.float32)
    standardized[present] = ((values - values.mean(0)) / values.std(0, correction=0).clamp_min(STD_FLOOR)).float()
    rng = torch.Generator(device='cpu').manual_seed(seed + SEED_OFFSET)
    donors = present[torch.randperm(len(present), generator=rng)]
    permuted = torch.zeros_like(standardized[:, 0])
    permuted[present] = standardized[donors, 0]
    assert torch.isfinite(raw).all() and torch.isfinite(standardized).all()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return dict(count=count, raw=raw, standardized=standardized, present_ids=present,
                salience_donor_ids=donors, permuted_salience=permuted), dict(
        examples=warm.shape[0] * warm.shape[1], backbone_forward_examples=5 * warm.shape[0] * warm.shape[1],
        verification_forward_examples=data.BATCH, seconds=perf_counter() - started,
    )


def feature_table(evidence, mode):
    sal, freq, echo = evidence['standardized'].unbind(-1)
    statistics = dict(sal=sal, freq=freq, echo=echo, perm=evidence['permuted_salience'], zero=torch.zeros_like(sal))
    first, second = FEATURES[mode]
    return torch.stack((torch.ones_like(sal), statistics[first], statistics[second]), dim=-1)


def verify_coverage(evidence, x):
    """Check frozen-table coverage without using these inputs to fit it."""
    assert (evidence['count'][query_ids(x)] > 0).all(), 'query token absent from old calibration'
