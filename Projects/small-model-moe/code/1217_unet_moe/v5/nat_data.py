"""Document selection and loss-only labels for T4 continuation."""
import numpy as np

from sae_collect import disjoint_documents


SPAN = 256
PRETRAIN_END = 65536
RESERVED_END = 155536
CALIBRATION_ROWS = 32
BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')


def select_documents(train, index, cfg, *, reserved_end=RESERVED_END):
    """Keep the exact requested slices or fail with the identity audit."""
    count = cfg['batch'] * (cfg['mix'] + cfg['review'])
    train_start, test_start = cfg['train_start'], cfg['test_start']
    train_end, test_end = train_start + count, test_start + cfg['test_rows']
    assert train_start >= reserved_end and test_start >= reserved_end
    assert train_end <= test_start or test_end <= train_start, 'train/test intervals overlap'
    assert max(train_end, test_end) <= len(train) == len(index)
    spans = dict(train=(train_start, train_end), test=(test_start, test_end))
    pools = {name: (train[a:b], index[a:b]) for name, (a, b) in spans.items()}
    kept, audit = disjoint_documents(train[:reserved_end], index[:reserved_end], pools)
    for name, (rows, _) in pools.items():
        assert rows.shape == (spans[name][1] - spans[name][0], SPAN + 1) and rows.dtype == np.uint16
        assert len(kept[name]) == len(rows), (name, audit[name])
    return pools, spans, audit


def review_mask(target_groups, review):
    """Select supervision only. Every input remains visible in both stages."""
    return target_groups <= 1 if review else np.ones(target_groups.shape, dtype=bool)


def updates(train, groups, cfg):
    """Yield one-based updates in stored order with an independent loss mask."""
    batch = cfg['batch']
    assert len(train) == batch * (cfg['mix'] + cfg['review'])
    for step, rows in enumerate(train.reshape(-1, batch, SPAN + 1), 1):
        x, y = rows[:, :-1], rows[:, 1:]
        tail = groups[y] >= 2
        keep = review_mask(groups[y], step > cfg['mix'])
        assert keep.any(), ('no supervised answers', step)
        exposure = dict(inputs=x.size, answers=int(keep.sum()), tails=int((keep & tail).sum()),
                        tail_targets_present=int(tail.sum()), tail_inputs=int((groups[x] >= 2).sum()))
        yield step, x, y, keep, exposure


def test_masks(rows, groups, *, batch=16):
    """Use prefix positions 0..t and transitions ending at positions 1..t."""
    t = rows.shape[1] - 1
    pos = np.arange(t)
    through = pos[None, :] <= pos[:, None]
    seen = np.empty((len(rows), t), dtype=bool)
    linked = np.empty_like(seen)
    for start in range(0, len(rows), batch):
        part = slice(start, start + batch)
        x, y = rows[part, :-1], rows[part, 1:]
        prior_y = y[:, :, None] == x[:, None, :]
        seen[part] = (prior_y & through).any(-1)
        # The earlier pair may overlap the current pair at its endpoint.
        prior_x = x[:, :, None] == x[:, None, :-1]
        linked[part] = (prior_x & prior_y[..., 1:] & through[:, 1:]).any(-1)
    bucket = groups[rows[:, 1:]]
    common, tail = bucket <= 1, bucket >= 2
    assert np.all(common ^ tail) and not (linked & ~seen).any()
    return dict(all=np.ones_like(seen), common=common, tail=tail, tail_first=tail & ~seen,
                tail_seen=tail & seen, tail_linked=tail & linked, tail_separate=tail & seen & ~linked)


def bucket_stats(loss, masks):
    assert np.isfinite(loss).all()
    for name in BUCKETS:
        assert masks[name].shape == loss.shape
        values = loss[masks[name]]
        total = float(values.sum(dtype=np.float64))
        yield dict(bucket=name, n=len(values), nll=total / len(values) if len(values) else None, nll_sum=total)
