"""Frozen natural-language minimal pairs at the official Qwen-Scope L14 site."""

import csv
import json
import sys

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from cluster_config import FIGURES, GROUPS, RECORD, RUN
from extract_official import MODEL, LOCK, assemble, digest, hide_unavailable_extensions, native, open_sae
from measure_clusters import export

OUTPUT = RECORD / 'ntp_context'
FAMILIES = {
    'door': (
        (' Alice', ' Bob'), (' John', ' Mary'),
        'On the night shift, the east door is assigned to{a} and the west door to{b}. The east door alarm rang. The guard should notify',
        'During the night shift,{a} covers the east door and{b} covers the west door. The east door alarm rang. The guard should notify',
    ),
    'handoff': (
        (' Alice', ' Bob'), (' John', ' Mary'),
        'In the handoff note, spare batteries are with{a} and spare cables are with{b}. To get a battery, the technician should call',
        'The handoff note says that{a} has the spare batteries and{b} has the spare cables. To get a battery, the technician should call',
    ),
    'condition': (
        (' red', ' blue'), (' green', ' yellow'),
        'Use the{a} cable if the display is dark and the{b} cable if it blinks. The display is dark. The technician chooses the',
        'For a dark display, select the{a} cable. For a blinking display, select the{b} cable. The display is dark. The technician chooses the',
    ),
    'fallback': (
        (' Alice', ' Bob'), (' John', ' Mary'),
        'Usually, contact{b} about the delivery. If the office is closed, contact{a} instead. The office is closed. The driver should call',
        'The usual delivery contact is{b}. With the office shut, the delivery contact changes to{a}. The office is closed. The driver should call',
    ),
}
DISTRACTORS = (' tomorrow', ' quickly', ' after', ' again')
FIXED_NAME_FAMILIES = {
    'door': ((' east', ' west'),
        'The{x} door is assigned to{a}, and the{y} door is assigned to{b}. The east door alarm rang. The guard should notify',
        'The guard roster lists{b} for the{y} door and{a} for the{x} door. The east door alarm rang. The guard should notify'),
    'handoff': ((' batteries', ' cables'),
        'For spare{x}, call{a}. For spare{y}, call{b}. The technician needs spare batteries. The technician should call',
        'The handoff sheet lists{b} for spare{y} and{a} for spare{x}. The technician needs spare batteries. The technician should call'),
    'shift': ((' morning', ' evening'),
        'The{x} shift is supervised by{a}; the{y} shift is supervised by{b}. The issue came up on the morning shift. The supervisor to contact is',
        'The schedule lists{b} as the{y} supervisor and{a} as the{x} supervisor. The issue came up on the morning shift. The supervisor to contact is'),
    'fallback': ((' urgent', ' routine'),
        'For{x} orders, call{a}. For{y} orders, call{b}. This order is urgent. The dispatcher should call',
        'The dispatch sheet lists{b} for{y} orders and{a} for{x} orders. This order is urgent. The dispatcher should call'),
}


def ranks():
    with (FIGURES / '03_cluster_frequency_distribution.csv').open() as stream:
        reference = list(csv.DictReader(stream))
    for k in GROUPS:
        rank = {int(row['group_id']): int(row['rank']) for row in reference
                if row['definition'] == 'energy10' and int(row['groups']) == k}
        with np.load(RUN / 'routing' / f'groups{k}' / 'qwen35_labels.npz') as cache:
            labels = cache['token_ppmi'].astype(int)
            labels[cache['shared']] = k
        tier = {g: ('high' if r <= k//4 else 'low' if r > 3*k//4 else 'mid') for g, r in rank.items()}
        yield k, labels, rank, tier


def native_weights():
    native.MODEL35 = MODEL
    config, layers, rope, embed = assemble('qwen35', 23)
    assert layers[15].layer_type == 'full_attention' and config.tie_word_embeddings
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    name = 'model.language_model.norm.weight'
    with safe_open(MODEL / index[name], framework='pt') as reader:
        final_weight = reader.get_tensor(name).cuda()
    return config, layers, rope, embed, final_weight


def format_pair(tokenizer, template, choices):
    answer_ids = [tokenizer.encode(w, add_special_tokens=False).ids for w in choices]
    assert all(len(ids) == 1 for ids in answer_ids), (choices, answer_ids)
    a, b = [ids[0] for ids in answer_ids]
    texts = [template.format(a=choices[0], b=choices[1]), template.format(a=choices[1], b=choices[0])]
    tokens = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    assert len(tokens[0]) == len(tokens[1]) and tokens[0][-1] == tokens[1][-1], texts
    evidence = [i for i, (x, y) in enumerate(zip(*tokens)) if x != y]
    assert len(evidence) == 2 and all({tokens[0][i], tokens[1][i]} == {a, b} for i in evidence), texts
    return texts, tokens, evidence, [a, b]


def fixed_name_pair(tokenizer, template, choices, roles):
    def single(piece):
        token, = tokenizer.encode(piece, add_special_tokens=False).ids
        return token

    answers = [single(name) for name in choices]
    role_ids = set(map(single, roles))
    texts = [template.format(a=choices[0], b=choices[1], x=x, y=y)
             for x, y in (roles, roles[::-1])]
    tokens = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    assert len(tokens[0]) == len(tokens[1]) and tokens[0][-1] == tokens[1][-1], texts
    changed = [i for i, (left, right) in enumerate(zip(*tokens)) if left != right]
    assert len(changed) == 2 and all({tokens[0][i], tokens[1][i]} == role_ids for i in changed), texts
    for row in tokens:
        assert all(row.count(name) == 1 for name in answers)
    evidence = [tokens[0].index(name) for name in answers]
    assert evidence == [tokens[1].index(name) for name in answers]
    assert sorted(tokens[0]) == sorted(tokens[1])
    return texts, tokens, evidence, answers


def run_layers(layers, rope, hidden):
    positions = torch.arange(hidden.shape[1], device=hidden.device)
    pos_ids = positions[None].expand(len(hidden), -1)
    rotary = rope(hidden, pos_ids[None].expand(3, -1, -1))
    blocked = torch.triu(torch.ones((len(positions), len(positions)), device=hidden.device,
                                   dtype=torch.bool), diagonal=1)
    mask = torch.zeros_like(blocked, dtype=hidden.dtype).masked_fill(blocked, -torch.inf)[None, None]
    for layer in layers:
        hidden = layer(hidden, position_embeddings=rotary, position_ids=pos_ids,
                       attention_mask=mask if layer.layer_type == 'full_attention' else None)
    return hidden


def collect_parts(hidden, enc, bias, decoder, decoder_bias, labels, groups):
    values, indices = torch.nn.functional.linear(hidden.float(), enc, bias).topk(50, dim=-1)
    contributions = decoder[indices] * values[..., None]
    classified = labels[indices.cpu().numpy()]
    outputs = {}
    for group in range(groups + 1):
        mask = torch.as_tensor(classified == group, device=hidden.device)
        outputs[group] = (contributions * mask[..., None]).sum(dim=-2)
    outputs['remainder'] = hidden.float() - decoder_bias - torch.stack(list(outputs.values())).sum(0)
    return outputs, indices.cpu().numpy(), values.cpu().numpy(), classified


def profile(a, b):
    n_a, n_b = a.norm().item(), b.norm().item()
    cosine = (a @ b).item()/(n_a*n_b) if n_a and n_b else None
    return dict(norm_a=n_a, norm_b=n_b, cosine=cosine, delta_norm=(a-b).norm().item())


def precision(scores):
    return scores[0] - scores[1]


@torch.inference_mode()
def run(fixed_names=False):
    hide_unavailable_extensions()
    from transformers import __version__ as transformers_version

    output = RECORD / 'ntp_fixed_names' if fixed_names else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    manifest = json.loads((RUN / 'qwen35' / 'extraction.json').read_text())
    assert digest(MODEL/'tokenizer.json') == manifest['tokenizer_sha256']
    assert digest(MODEL/'config.json') == manifest['model_config_sha256']
    assert digest(MODEL.parent/'SAE-Res-Qwen3.5-2B-Base-W32K-L0_50'/'layer14.sae.pt') == manifest['checkpoint_sha256']
    if fixed_names:
        prepared = [(family, item, variant, fixed_name_pair(tokenizer, template, choices, roles))
                    for family, (roles, *templates) in FIXED_NAME_FAMILIES.items()
                    for item, choices in enumerate(((' Alice', ' Bob'), (' John', ' Mary')), 1)
                    for variant, template in enumerate(templates, 1)]
    else:
        prepared = [(family, item, variant, format_pair(tokenizer, template, choices))
                    for family, (choice1, choice2, *templates) in FAMILIES.items()
                    for item, choices in enumerate((choice1, choice2), 1)
                    for variant, template in enumerate(templates, 1)]
    print(f'Tokenized and checked {len(prepared)} pairs', flush=True)
    config, layers, rope, embed, final = native_weights()
    state = open_sae()
    enc, bias, decoder, decoder_bias = (state[key].cuda() for key in ('W_enc', 'b_enc', 'W_dec', 'b_dec'))
    decoder = decoder.T.contiguous()
    distractor_ids = [tokenizer.encode(word, add_special_tokens=False).ids[0] for word in DISTRACTORS]
    assert all(len(tokenizer.encode(word, add_special_tokens=False).ids) == 1 for word in DISTRACTORS)
    grouping = list(ranks())
    raw, geometric, activated, patched, para = [], [], [], [], []
    previous = {}
    rng = torch.Generator(device='cuda').manual_seed(120425)

    for family, item, variant, (texts, native_ids, evidence, answers) in prepared:
        key = f'{family}_{item}_{variant}'
        ids = torch.tensor(native_ids, device='cuda')
        q_site = ids.shape[1] - 1
        hidden = run_layers(layers[:15], rope, embed[ids])
        readout = embed[answers + distractor_ids].float()

        def score(x):
            final_state = run_layers(layers[15:], rope, x)[:, -1].float()
            final_state = final_state * torch.rsqrt(final_state.square().mean(-1, keepdim=True) + config.rms_norm_eps)
            return (final_state * (1 + final.float())) @ readout.T

        scores = score(hidden)
        gaps = [precision(row).item() for row in scores]
        supported = gaps[0] > 0 and gaps[1] < 0
        changed = [i for i, (left, right) in enumerate(zip(*native_ids)) if left != right]
        for side in (0, 1):
            raw.append(dict(pair=key, family=family, item=item, variant=variant, side='AB'[side],
                            prefix=texts[side], expected=tokenizer.decode([answers[side]]),
                            alternative=tokenizer.decode([answers[1-side]]), query_id=int(ids[side, -1]),
                            query_token=repr(tokenizer.decode([native_ids[side][-1]])), position=q_site,
                            evidence_positions=' '.join(map(str,evidence)), changed_positions=' '.join(map(str,changed)),
                            margin_a_minus_b=gaps[side],
                            candidate_type_gap=(torch.logsumexp(scores[side,:2], 0) -
                                                torch.logsumexp(scores[side,2:], 0)).item(),
                            both_correct=supported))

        for k, labels, rank, tier in grouping:
            parts, active_ids, active_values, assigned = collect_parts(hidden, enc, bias, decoder, decoder_bias,
                                                                        labels, k)
            sites = [('query',q_site), *[(f'evidence_{i+1}', pos) for i,pos in enumerate(evidence)]]
            for label, pos in sites:
                for group in range(k+1):
                    name = 'common' if group == k else tier[group]
                    geometric.append(dict(pair=key, family=family, groups=k, group_id=group,
                                          rank=rank.get(group), tier=name, site=label, position=pos,
                                          **profile(parts[group][0,pos], parts[group][1,pos])))
                for side in (0, 1):
                    for feature, coeff, group in zip(active_ids[side,pos], active_values[side,pos], assigned[side,pos]):
                        activated.append(dict(pair=key, groups=k, side='AB'[side], site=label, position=pos,
                                              token_id=native_ids[side][pos], token=repr(tokenizer.decode([native_ids[side][pos]])),
                                              feature_id=int(feature), coefficient=float(coeff), group_id=int(group),
                                              rank=rank.get(group), tier='common' if group == k else tier.get(group,'unassigned')))
            for group in range(k+1):
                history_key = (family, item, k, group)
                q_vectors = parts[group][:,q_site]
                if variant == 1:
                    previous[history_key] = q_vectors.clone(), native_ids[0][-1], q_site, gaps
                else:
                    original, original_token, original_position, original_gaps = previous.pop(history_key)
                    assert original_token == native_ids[0][-1]
                    for side in (0, 1):
                        para.append(dict(pair=key, family=family, groups=k, group_id=group, rank=rank.get(group),
                                         tier='common' if group == k else tier[group], side='AB'[side],
                                         original_position=original_position, changed_position=q_site,
                                         original_gap=original_gaps[side], changed_gap=gaps[side],
                                         **profile(original[side], q_vectors[side])))
            members = {band: [g for g in rank if tier[g] == band] for band in ('high','mid','low')}
            deltas = {band: torch.stack([parts[g][1]-parts[g][0] for g in selected]).sum(0)
                      for band, selected in members.items()}
            deltas.update(common=parts[k][1]-parts[k][0], remainder=parts['remainder'][1]-parts['remainder'][0],
                          full=hidden[1].float()-hidden[0].float(), sham=torch.zeros_like(hidden[0].float()))
            deltas.update({f'cluster_{rank[g]}': parts[g][1]-parts[g][0] for g in rank})
            batch, intervention = [], []
            patch_sites = [('query', [q_site]), ('evidence', evidence)]
            if fixed_names:
                patch_sites.extend((f'evidence_{i+1}', [pos]) for i, pos in enumerate(evidence))
            for side in (0,1):
                for role, positions in patch_sites:
                    for band, diffs in deltas.items():
                        if role.startswith('evidence_') and band.startswith('cluster_'):
                            continue
                        change = diffs[positions] * (1 if side == 0 else -1)
                        for control in ('actual','random') if band in members else ('actual',):
                            applied = change
                            if control == 'random':
                                random = torch.randn(change.shape, device=change.device, generator=rng)
                                applied = random * (change.norm(dim=-1,keepdim=True) / random.norm(dim=-1,keepdim=True))
                            updated = hidden[side].clone()
                            updated[positions] = (updated[positions].float() + applied).to(updated.dtype)
                            batch.append(updated)
                            intervention.append((side,role,band,control,applied.norm().item()))
            result = torch.cat([score(block) for block in torch.stack(batch).split(32)])
            for outcome, (side, role, band, control, norm) in zip(result, intervention):
                value = precision(outcome).item()
                shift = (value-gaps[side]) * (-1 if side == 0 else 1)
                patched.append(dict(pair=key, family=family, groups=k, side='AB'[side], site=role, component=band,
                                    control=control, both_correct=supported, applied_norm=norm,
                                    native_gap=gaps[side], donor_gap=gaps[1-side], patched_gap=value, donor_shift=shift,
                                    gap_fraction=shift/(gaps[0]-gaps[1]) if supported else None))
        print(key, [round(gap,3) for gap in gaps], 'supported', supported, flush=True)
    for stem, rows in [('native_predictions',raw), ('cluster_geometry',geometric),
                       ('sae_activations',activated), ('cluster_patches',patched), ('query_paraphrases',para)]:
        export(output / (stem + '.csv'), rows)
    (output / 'receipt.json').write_text(json.dumps(dict(pairs=len(prepared), device=torch.cuda.get_device_name(),
        pytorch=torch.__version__, transformers=transformers_version, cluster_sizes=list(GROUPS), seed=120425,
        fixed_evidence_token_ids=fixed_names,
        frozen_sae_sha256=manifest['checkpoint_sha256'], tokenizer_sha256=manifest['tokenizer_sha256']),
        indent=2) + '\n')


if __name__ == '__main__':
    import fcntl

    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] not in ([], ['--fixed-names']):
            raise SystemExit('Usage: ntp_context_pairs.py [--fixed-names]')
        run(fixed_names=bool(sys.argv[1:]))
