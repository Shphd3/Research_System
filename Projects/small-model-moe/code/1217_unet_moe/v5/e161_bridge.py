"""Counterbalanced prior knowledge and novel people in the E147 language world."""
import argparse
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import e150_forks as forks

prior, u, engine, e99 = forks.prior, forks.u, forks.engine, forks.e99
PERSON = 'Sam Ben Mike William Harry Alex Richard Thomas Jason Bob Henry Kevin'.split()
PARENTS = {f'{stem}{r}': (seed, r) for seed, stem in (
    (14701, 'e147c'), (14702, 'e157a'), (14703, 'e157b')) for r in range(3)}
DOSES = (0, 1, 2, 4, 8, 16)
LR = .0001
ARMS = tuple(product(('focus', 'support'), ('direct', 'reverse')))
KIND = 'v5_e161_bridge'


def design(truth, pair, control, reverse):
    """Return B/C indices and A/B/C parity. Rotation and learned priors are unavailable."""
    # Every other step identifies the subject without using a focal site.
    idx = np.arange(8)
    b = 8 + 2 * pair + idx % 2
    locations = np.zeros(16, dtype=np.int64)
    locations[1::2] = 2 * truth[1, b] if control else b
    events = np.zeros_like(locations)
    events[1::2] = 2 * ((idx // 2) % 2)
    persons = np.arange(2, dtype=np.int64) ^ int(reverse)
    labels = (truth[1, locations] ^ truth[2, events])[:, None] ^ persons
    exam = np.array(list(product((1, 3), (1, 3), (0, 1))), dtype=np.int64)
    answers = truth[1, exam[:, 0]] ^ truth[2, exam[:, 1]] ^ persons[exam[:, 2]]
    return locations, events, labels, exam, answers


def lesson(trials, pack, lex, people, unit, kind, polarity):
    truth = trials['truth']
    colors = np.array([lex['colors'][k] for k in prior.COLOR_PIECES])
    ids = [np.asarray(lex['roles'][role]['ids']) for role in 'bc']
    persons = people[2 * unit:2 * unit + 2]
    b, c, bits, exam, answers = design(truth, unit, kind == 'support', polarity == 'reverse')
    def prompts(template, loc, scene, who):
        x = np.tile(pack['base_x'][template], (len(loc), 1))
        assert trials['base'][template, 4] == template
        x[:, 2], x[:, 4], x[:, 6] = ids[1][scene], ids[0][loc], persons[who]
        return x
    train_x = prompts(0, b.repeat(2), c.repeat(2), np.tile([0, 1], 16)).reshape(16, 2, 9)
    test_x = prompts(1, *exam.T)
    bridge = trials['bridge']
    check = (bridge[:, 5] == unit) & (bridge[:, 6] == 1)
    assert check.sum() == 8 and len(pack['old_y']) == 64
    px = np.concatenate((test_x, pack['bridge_x'][check], pack['old_x']))
    py = np.concatenate((colors[answers], pack['bridge_y'][check], pack['old_y']))
    assert (train_x[:, 0, 8] != test_x[0, 8]).all()
    assert not np.isin(train_x[..., 4], test_x[:, 4]).any()
    assert not np.isin(train_x[..., 2], test_x[:, 2]).any()
    return dict(train_x=train_x, train_y=colors[bits], probe_x=px, probe_y=py, change=answers != bits[0, exam[:, 2]])


def known_sites(trials, rotation):
    sites = []
    for unit in range(6):
        seen = []
        for name in ('singles', 'neutral'):
            t = trials[name]
            rows = (t[:, 5] == unit) & (t[:, 6] == 1)
            seen.append(int(rows.sum()))
        assert sorted(seen) == [0, 256]
        known = seen[0] == 256
        assert known == ((unit + rotation) % 3 != 1)
        sites.append(known)
    return sites


def parent_inputs(parent):
    p = u.ROOT / 'analysis' / parent
    m = u.read(p / 'manifest.json')
    u.check_files(p, m['files'])
    c, f = m['config'], m['finish']
    assert m['kind'] == 'v5_e147_curriculum_ordered' and not c['pilot']
    assert (c['seed'], c['rotation']) == PARENTS[parent] and c['tag'] == parent
    assert (c['order'], c['neutral'], c['epochs']) == ('cba', 'marker', 16)
    assert f == u.read(p / 'finish.json') and f['reload']['exact']
    assert f['checkpoints']['final.pt'] == dict(step=704, tokens=90112, sha256=m['files']['final.pt'])
    corpus = c['sources']['corpus']
    e99.check_binding(corpus)
    tokens = Path(corpus['path']) / 'tokenizer.json'
    assert u.sha(tokens) == corpus['files']['tokenizer.json']
    vocab = u.read(tokens)['model']['vocab']
    people = np.array([vocab['Ġ' + word] for word in PERSON])
    lex = u.read(p / 'lexicon.json')
    with np.load(p / 'trials.npz') as t, np.load(p / 'packed.npz') as k:
        trials, pack = dict(t), dict(k)
    assert len(np.unique(people)) == 12 and not np.isin(people, pack['history_x']).any()
    assert not np.isin(people, pack['history_y']).any()
    assert (pack['base_x'][:2, 8] == [vocab['Ġwear'], vocab['Ġget']]).all()
    return p, m, trials, pack, lex, people, known_sites(trials, c['rotation'])


def restore_branch(path, digest, parent_path):
    assert u.sha(path) == digest
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['tokens'] == 32 and state['step'] == state['data_cursor'] == 16
    cfg = state['config']
    model, _, origin = prior.load_prior(parent_path, sha256=cfg['parent_sha256'])
    assert engine.fingerprint(model) == cfg['parent_fingerprint']
    assert origin['config'] == cfg['parent_config']
    arm = forks.DonorUpdate(model, 'full', 'all', cfg['lr'], {})
    model.load_state_dict(state['model'], strict=True)
    arm.opt.load_state_dict(state['optimizer'])
    engine.load_rng(state['rng'])
    assert all(arm.opt.state[t]['step'].item() == 16 for t in arm.trainable)
    e99.exact_tree(prior._snapshot(model, arm.opt), (state['model'], state['optimizer'], state['rng']))
    return arm, state

def run(tag, parent, pilot):
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    p, m, trials, pack, lex, people, known = parent_inputs(parent)
    cp = p / 'final.pt'
    digest = m['files']['final.pt']
    model, old_opt, origin = prior.load_prior(cp, sha256=digest)
    del old_opt
    assert origin['config'] == m['config']
    fingerprint = engine.fingerprint(model)
    assert fingerprint == m['finish']['final_fingerprint']
    c = m['config']
    device = model.lm_head.weight.device
    assert device.type == 'cuda'
    units = (0,) if pilot else tuple(range(6))
    cfg = dict(command=sys.orig_argv, tag=tag, parent=parent, parent_config=c, parent_sha256=digest,
               parent_manifest_sha256=u.sha(p / 'manifest.json'), parent_fingerprint=fingerprint,
               people=PERSON, person_ids=people.tolist(), pilot=pilot, units=units, lr=LR,
               bf16=c['bf16'], arch=c['arch'], lb=.01, doses=DOSES, known=known, review_lr=forks.REVIEW_LR,
               review_seed=forks.REVIEW_SEED, probe_order=['new8', 'location8', 'old64'],
               optimizer='new full AdamW .9 .95, wd 0, global clip 1, no aux during donor')
    out.mkdir(exist_ok=False)
    code = prior.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e161_bridge.py'), Path(forks.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    u.save(out / 'config.json', cfg)
    review = np.random.default_rng(forks.REVIEW_SEED).permutation(1024).reshape(8, 128)
    bx, by, reviews = [torch.as_tensor(t, device=device) for t in (pack['base_x'], pack['base_y'], review)]
    dev = np.load(Path(c['sources']['corpus']['path']) / 'dev.npy', mmap_mode='r')[:1]
    dev = torch.tensor(dev, dtype=torch.long, device=device)
    events = engine.tensorboard(out)
    receipts = {}
    try:
        for unit, (kind, polarity) in product(units, ARMS):
            label = f'u{unit}_{kind}_{polarity}'
            raw = lesson(trials, pack, lex, people, unit, kind, polarity)
            data = {k: torch.as_tensor(v, device=device) for k, v in raw.items()}
            forks.reset(model, origin, fingerprint)
            torch.cuda.reset_peak_memory_stats(device)
            arm = forks.DonorUpdate(model, 'full', 'all', LR, {})
            values, updates = {}, []

            def measure(mark, tokens):
                scores = forks.measure(model, data['probe_x'], data['probe_y'], dev,
                                       lex['colors'], bf16=cfg['bf16'])
                for metric, v in scores.items():
                    values[f'{mark}_{metric}'] = v
                for part, sl in zip(('new', 'location', 'old'), (slice(8), slice(8, 16), slice(16)), strict=True):
                    ok = scores['argmax'][sl] == raw['probe_y'][sl]
                    events.tb.add_scalar(f'{label}/{part}/ce', scores['nll'][sl].mean(), tokens)
                    events.tb.add_scalar(f'{label}/{part}/top1', ok.mean(), tokens)

            measure('dose0', 0)
            for step in range(1, 17):
                x, y = data['train_x'][step - 1], data['train_y'][step - 1]
                (ce, norm), sec = forks.timed(device, lambda: arm.step(x, y, cfg['bf16']))
                updates.append(forks.record_update(events, label, 2 * step, 2, LR, ce.item(), norm.item(), sec))
                if step in DOSES:
                    measure(f'dose{step}', 2 * step)
            peak = torch.cuda.max_memory_allocated(device)
            assert all(arm.opt.state[t]['step'].item() == 16 for t in arm.trainable)
            if label == 'u0_focus_direct':
                path = out / 'dose16.pt'
                weights, optimizer, rng = prior._snapshot(model, arm.opt)
                engine.save_state(path, dict(model=weights, optimizer=optimizer, rng=rng, config=cfg, label=label,
                                             step=16, data_cursor=16, tokens=32, review_rows=review.tolist()))
                checksum = u.sha(path)
                other, saved = restore_branch(path, checksum, cp)
                e99.exact_tree(prior._snapshot(model, arm.opt), prior._snapshot(other.model, other.opt))
                del other, saved, weights, optimizer
                representative = dict(file=path.name, sha256=checksum, label=label, exact=True)
            arm.release()
            del arm
            torch.cuda.reset_peak_memory_stats(device)
            updates.extend(forks.review_steps(cfg, model, bx, by, reviews, events, label, 32))
            measure('review', 1056)
            np.savez_compressed(out / f'{label}.npz', **raw, **values, review_rows=review)
            receipts[label] = dict(updates=updates, donor_peak=peak, review_peak=torch.cuda.max_memory_allocated(device))
            u.save(out / f'{label}.json', receipts[label])
            events.tb.flush()
            print(tag, label, 'targets', updates[-1]['tokens'], flush=True)
    finally:
        events.close()
    forks.reset(model, origin, fingerprint)
    for name, h in code.items():
        assert u.sha(Path(name)) == u.sha(out / 'src' / Path(name).name) == h
    assert u.sha(p / 'manifest.json') == cfg['parent_manifest_sha256'] and u.sha(cp) == digest
    finish = dict(representative=representative, arms=list(receipts), targets=len(receipts) * 1056,
                  updates=len(receipts) * 24, update_seconds=sum(item['seconds'] for a in receipts.values()
                                                                for item in a['updates']))
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind=KIND, config=cfg, finish=finish, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=PARENTS)
    parser.add_argument('--pilot', action='store_true')
    run(**vars(parser.parse_args()))
