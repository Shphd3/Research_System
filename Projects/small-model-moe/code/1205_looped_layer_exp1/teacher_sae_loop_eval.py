"""Label shared text-prefix boundaries with a frozen teacher and score saved loop checkpoints."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from experiment1 import Config, LoopedTransformer, SAE_GROUPS, TokenSequences, load_sae_masks
from migrate_checkpoint import sha
from prepare_data import publish


TEACHER = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
SAE = Path('/data/250010109/MoE_Router/experiments/20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt')
CONTEXT = 4096
EOT = 50256
VOCAB = 50257
LAYER = 27


@dataclass
class Fragment:
    sequence: int
    teacher_ids: list
    teacher_positions: np.ndarray
    student_positions: np.ndarray


def byte_vocabulary(tokenizer):
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    byte_map = {char: value for value, char in bytes_to_unicode().items()}
    vocab = [b''] * tokenizer.get_vocab_size()
    for token, idx in tokenizer.get_vocab().items():
        if all(char in byte_map for char in token):
            vocab[idx] = bytes(byte_map[char] for char in token)
        else:
            vocab[idx] = token.encode('utf-8')
    return vocab


def align(sequences, teacher_tokenizer, student_bytes, teacher_bytes):
    fragments = []
    aligned = np.zeros((len(sequences), CONTEXT), dtype=bool)
    pending = []
    skipped = {'utf8_fragment_positions': 0, 'teacher_byte_mismatch_positions': 0}

    def flush():
        for (row, start, pieces, raw, _), encoding in zip(pending, teacher_tokenizer.encode_batch(
                [item[-1] for item in pending], add_special_tokens=False)):
            ids = encoding.ids
            teacher_pieces = [teacher_bytes[t] for t in ids]
            if not ids or b''.join(teacher_pieces) != raw:
                skipped['teacher_byte_mismatch_positions'] += len(pieces)
                continue
            ends_teacher = np.cumsum([len(p) for p in teacher_pieces])
            ends_student = np.cumsum([len(p) for p in pieces])
            positions = np.searchsorted(ends_teacher, ends_student)
            exact = ends_teacher[positions] == ends_student
            exact &= sequences[row, start + 1:start + len(pieces) + 1] != EOT
            if exact.any():
                columns = start + np.flatnonzero(exact)
                aligned[row, columns] = True
                fragments.append(Fragment(row, ids, positions[exact], columns))
        pending.clear()

    for row, seq in enumerate(sequences):
        separators = np.flatnonzero(seq[:CONTEXT] == EOT)
        for left, right in zip([-1, *separators], [*separators, CONTEXT]):
            start = left + 1
            if start >= right:
                continue
            pieces = [student_bytes[t] for t in seq[start:right]]
            raw = b''.join(pieces)
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError:
                skipped['utf8_fragment_positions'] += len(pieces)
                continue
            pending.append((row, start, pieces, raw, text))
            if len(pending) == 64:
                flush()
    if pending:
        flush()
    return fragments, aligned, skipped


class Teacher:
    def __init__(self):
        # The text-only evaluator uses SDPA and skips the base image's optional FA2 and vision extensions.
        sys.modules['flash_attn'] = None
        from transformers import AutoModel
        from transformers.utils import import_utils

        import_utils._torchvision_available = False
        self.model = AutoModel.from_pretrained(TEACHER, local_files_only=True, torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').cuda().eval()
        assert self.model.config.hidden_size == 1024 and len(self.model.layers) == 28
        sae = torch.load(SAE, map_location='cpu', weights_only=False, mmap=True)
        assert sae['format'] == 'a15_topk_sae_v1'
        assert sae['config'] == {'d_model': 1024, 'n_latents': 30000, 'k': 32, 'postact_fn': 'relu_topk'}
        assert sae['metadata']['layer'] == LAYER
        self.weight = sae['state_dict']['encoder.weight'].to('cuda', dtype=torch.bfloat16)
        self.bias = sae['state_dict']['encoder.bias'].to('cuda', dtype=torch.bfloat16)

    @torch.inference_mode()
    def batch(self, fragments):
        width = max(len(f.teacher_ids) for f in fragments)
        ids = torch.full((len(fragments), width), 151643, dtype=torch.int64)
        mask = torch.zeros_like(ids)
        lengths = [len(f.teacher_positions) for f in fragments]
        examples = torch.as_tensor(np.repeat(np.arange(len(fragments)), lengths), device='cuda')
        positions = torch.as_tensor(np.concatenate([f.teacher_positions for f in fragments]), device='cuda')
        for i, f in enumerate(fragments):
            ids[i, :len(f.teacher_ids)] = torch.as_tensor(f.teacher_ids)
            mask[i, :len(f.teacher_ids)] = 1
        captured = []

        def capture(_module, args):
            captured.append(args[0][examples, positions])

        handle = self.model.layers[LAYER].mlp.register_forward_pre_hook(capture)
        try:
            self.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False)
        finally:
            handle.remove()
        assert len(captured) == 1
        indices = []
        for hidden in captured[0].split(1024):
            activation = F.linear(hidden, self.weight, self.bias).relu()
            values, features = activation.topk(32, dim=-1, sorted=False)
            indices.append(torch.where(values > 0, features, -1).to(torch.int32))
        flat = torch.cat(indices).cpu().numpy()
        return np.split(flat, np.cumsum(lengths)[:-1])

    def features(self, fragments, name):
        ordered = sorted(fragments, key=lambda f: len(f.teacher_ids))
        start = seen = 0
        while start < len(ordered):
            end = start + 1
            while end < len(ordered) and (end - start + 1) * len(ordered[end].teacher_ids) <= 8192:
                end += 1
            batch = ordered[start:end]
            for f, features in zip(batch, self.batch(batch)):
                yield f, features
                seen += len(features)
            if seen // 250_000 != (seen - sum(len(f.teacher_positions) for f in batch)) // 250_000:
                print(f'{name}: {seen:,} aligned prefix positions annotated', flush=True)
            start = end


def match_targets(targets, rare, controls):
    values = targets.reshape(-1)
    rng = np.random.default_rng(0)

    def ordered_indices(group):
        indices = rng.permutation(np.flatnonzero(group))
        indices = indices[np.argsort(values[indices], kind='stable')]
        counts = np.bincount(values[indices], minlength=VOCAB)
        return indices, counts

    a, na = ordered_indices(rare)
    b, nb = ordered_indices(controls)
    quota = np.minimum(na, nb)

    def select(indices, counts):
        ids = values[indices]
        offsets = np.cumsum(counts) - counts
        return indices[np.arange(len(indices)) - offsets[ids] < quota[ids]]

    a, b = select(a, na), select(b, nb)
    assert np.array_equal(np.bincount(values[a], minlength=VOCAB), np.bincount(values[b], minlength=VOCAB))
    return a, b


def write_arrays(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def label(root, calibration_sequences=256, holdout_sequences=1024):
    data = root / 'input/bins'
    output = root / 'teacher_sae'
    output.mkdir(exist_ok=True)
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    student = Tokenizer.from_file(manifest['tokenizer_path'])
    qwen = Tokenizer.from_file(str(TEACHER / 'tokenizer.json'))
    student_bytes, teacher_bytes = byte_vocabulary(student), byte_vocabulary(qwen)
    train = TokenSequences(str(data), 'train', CONTEXT, limit=calibration_sequences)
    heldout = TokenSequences(str(data), 'heldout', CONTEXT, limit=holdout_sequences)
    teacher = Teacher()
    fragments, calibration_mask, calibration_skipped = align(train.get(range(len(train))).numpy(), qwen,
                                                               student_bytes, teacher_bytes)
    positions = int(calibration_mask.sum())
    print(f'Calibration: {positions:,} exactly aligned prefix positions', flush=True)
    counts = np.zeros(30000, dtype=np.int64)
    support = [set() for _ in range(calibration_sequences)]
    for fragment, features in teacher.features(fragments, 'Calibration'):
        active = features[features >= 0]
        counts += np.bincount(active, minlength=30000)
        support[fragment.sequence].update(np.unique(active))
    sequences_per_feature = np.zeros_like(counts)
    for features in support:
        sequences_per_feature[sorted(features)] += 1
    eligible = np.flatnonzero((counts >= 32) & (sequences_per_feature >= 8))
    eligible = eligible[np.lexsort((eligible, counts[eligible]))]
    rare_ids = eligible[:len(eligible) // 5]
    assert len(rare_ids) > 0, 'Insufficient rare-feature support on the calibration split'
    selected = np.zeros(30000, dtype=bool)
    selected[rare_ids] = True
    print(f'Frozen rare bucket: {len(rare_ids):,} features', flush=True)

    sequences = heldout.get(range(len(heldout))).numpy()
    fragments, aligned, heldout_skipped = align(sequences, qwen, student_bytes, teacher_bytes)
    print(f'Held-out: {int(aligned.sum()):,} exactly aligned prefix positions', flush=True)
    rare = np.zeros_like(aligned)
    for fragment, features in teacher.features(fragments, 'Held-out'):
        active = ((features >= 0) & selected[np.maximum(features, 0)]).any(axis=1)
        rare[fragment.sequence, fragment.student_positions] = active
    matched, controls = match_targets(sequences[:, 1:], rare, aligned & ~rare)
    masks = rare.astype(np.uint8)
    masks.flat[matched] |= 2
    masks.flat[controls] |= 4
    assert len(matched) and len(matched) == len(controls)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    metadata = dict(teacher_asset='model_qwen3_0p6b_base_official_a5', teacher_layer=LAYER,
                    teacher_tokenizer_asset='tokenizer_qwen3_0p6b_base_official_a5', hook='mlp.forward_pre_hook.args[0]',
                    teacher_sae_asset='sae_qwen3_0p6b_e16_layer27_final_1b', sae_sha256=sha(SAE),
                    teacher_tokenizer_sha256=sha(TEACHER / 'tokenizer.json'), teacher_weights_sha256=sha(TEACHER / 'model.safetensors'),
                    sae_width=30000, sae_top_k=32, sae_encoder_dtype='bfloat16',
                    data_asset='dclm_gpt2_loop_exp1_bins_20261205', data_manifest_sha256=digest,
                    student_tokenizer_sha256=manifest['tokenizer_sha256'], calibration_sequences=calibration_sequences,
                    calibration_aligned_positions=positions, min_occurrences=32, min_sequences=8, rare_fraction=0.2,
                    eligible_features=len(eligible), rare_features=len(rare_ids),
                    rare_calibration_count_range=[int(counts[rare_ids].min()), int(counts[rare_ids].max())],
                    heldout_sequences=holdout_sequences, total_positions=holdout_sequences*CONTEXT,
                    aligned_positions=int(aligned.sum()), rare_positions=int(rare.sum()),
                    matched_positions_per_group=len(matched), calibration_skips=calibration_skipped, heldout_skips=heldout_skipped,
                    masks={'bit0': SAE_GROUPS[0], 'bit1': SAE_GROUPS[1], 'bit2': SAE_GROUPS[2]})
    publish(output / 'labels.json', metadata)
    name = 'heldout_labels.npz' if holdout_sequences == 1024 else 'smoke_labels.npz'
    write_arrays(output / name, masks=masks, data_manifest_sha256=digest, rare_feature_ids=rare_ids,
                 calibration_counts=counts, calibration_sequences_per_feature=sequences_per_feature)
    print(json.dumps(metadata, indent=2), flush=True)


def checkpoints(root):
    past = json.loads((root / 'recovery_step4700/receipt.json').read_text())
    current = json.loads((root / 'recovery_4x5090/receipt.json').read_text())
    return [(past, (1,)), (current['plateaus']['R1'], (1, 2)),
            (current['plateaus']['R2'], (1, 2, 3)), (current, (3,))]


@torch.inference_mode()
def score(root):
    path = root / 'teacher_sae'
    data = root / 'input/bins'
    sequences = TokenSequences(str(data), 'heldout', CONTEXT, limit=1024)
    masks = load_sae_masks(path / 'heldout_labels.npz', data, (len(sequences), CONTEXT))
    mask_gpu = torch.from_numpy(masks).cuda()
    existing = path / 'points.json'
    rows = json.loads(existing.read_text()) if existing.exists() else []
    totals = {key: int(((masks & (1 << g)) != 0).sum()) for g, key in enumerate(SAE_GROUPS)}
    for checkpoint_info, loop_choices in checkpoints(root):
        checkpoint_path = checkpoint_info['checkpoint']
        step = checkpoint_info['step']
        completed = {r['loops'] for r in rows if r['step'] == step}
        if set(loop_choices).issubset(completed):
            continue
        ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
        model = LoopedTransformer(Config(**ck['config'])).cuda().eval()
        model.load_state_dict(ck['model'])
        assert ck['state']['step'] == step
        native = ck['state']['loops']
        for loops in loop_choices:
            if loops in completed:
                continue
            sums = torch.zeros((len(sequences), 1 + len(SAE_GROUPS)), dtype=torch.float64, device='cuda')
            for start in range(0, len(sequences), 4):
                ids = list(range(start, min(start + 4, len(sequences))))
                inputs = sequences.get(ids).cuda()
                tokens = inputs[:, 1:]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(inputs[:, :-1], loops)
                    nll = F.cross_entropy(logits.flatten(0, 1).float(), tokens.flatten(), reduction='none')
                nll = nll.view_as(tokens).double()
                sums[ids, 0] = nll.sum(1)
                for g in range(len(SAE_GROUPS)):
                    sums[ids, g + 1] = torch.where((mask_gpu[ids] & (1 << g)) != 0, nll, 0).sum(1)
                del logits
            per_sequence = sums.cpu().numpy()
            counts = np.asarray([len(sequences) * CONTEXT, *totals.values()])
            losses = per_sequence.sum(axis=0) / counts
            assert np.isfinite(losses).all()
            if loops == native and 'loss' in checkpoint_info:
                assert math.isclose(losses[0], checkpoint_info['loss'], abs_tol=0.003), (step, loops, losses[0])
            kind = 'eval' if native == loops else ('loop_added' if loops > native else 'loop_removed')
            row = dict(kind=kind, step=step, loops=loops, trained_loops=native, tokens=step*64*CONTEXT,
                       source='checkpoint_replay', checkpoint_sha256=checkpoint_info['sha256'], **{'eval/loss': float(losses[0])})
            for i, key in enumerate(SAE_GROUPS, start=1):
                row[f'eval/{key}_tokens'] = totals[key]
                row[f'eval/{key}_loss'] = float(losses[i])
            write_arrays(path / f'step{step}_r{loops}_loss_sums.npz', loss_sums=per_sequence)
            rows.append(row)
            publish(existing, rows)
            print(json.dumps(row), flush=True)
        del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['label', 'score'])
    parser.add_argument('--calibration-sequences', type=int, default=256)
    parser.add_argument('--heldout-sequences', type=int, default=1024)
    args = parser.parse_args()
    if args.stage == 'label':
        label(args.root, args.calibration_sequences, args.heldout_sequences)
    else:
        score(args.root)
