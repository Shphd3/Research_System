import numpy as np
import pandas as pd
import pytest

import meeting_native as native


def synthetic():
    classes = np.array([[0, 1, 0], [2, 3, 3]])
    masks = dict(all=np.ones_like(classes, dtype=bool), common=classes == 0, tail=classes > 0,
                 tail_first=classes == 1, tail_seen=classes > 1, tail_linked=classes == 2,
                 tail_separate=classes == 3)
    a = np.array([[0, -1, 0], [2, 3, 4]], dtype=np.float32)
    b = np.array([[1, 1, 0], [1, 5, 2]], dtype=np.float32)
    losses = {}
    for model, shift in (('one', 0), ('two', -2)):
        loss = {'native': np.full_like(a, 4)}
        for stage, scale in (('mix', 1), ('final', 2)):
            for arm, delta in ((native.A, a), (native.B, b)):
                loss[f'{arm}_{stage}'] = loss['native'] + scale * (delta + shift)
        losses[model] = loss
    counts = np.stack([masks[key].sum(-1) for key in native.BUCKETS], axis=-1)
    return losses, native.document_totals(losses, masks), counts


def test_bounds_use_pointwise_minima_strict_harm_and_shared_token_counts():
    models, totals, counts = synthetic()
    rows = native.bounds_table(models, totals, counts).set_index(['model', 'stage', 'bucket'])
    one = rows.loc['one', 'mix', 'all']
    assert one['oracle2_minus_native'] == pytest.approx(5 / 6)
    assert one['oracle3_minus_native'] == pytest.approx(-1 / 6)
    assert one['both_worse_fraction'] == .5
    pooled = rows.loc['pooled', 'mix', 'all']
    assert (pooled['n'], pooled['model_token_count'], pooled['native_nll']) == (6, 12, 4)
    assert pooled['oracle2_minus_native'] == pytest.approx(-1 / 6)
    assert pooled['oracle3_minus_native'] == pytest.approx(-.75)
    assert pooled['both_worse_fraction'] == pytest.approx(1 / 3)
    assert rows.loc['pooled', 'final', 'all']['oracle2_minus_native'] == pytest.approx(-1 / 3)
    linked = rows.loc['pooled', 'mix', 'tail_linked']
    assert (linked['n'], linked['model_token_count'], linked['oracle2_minus_native']) == (1, 2, 0)


def test_paired_estimate_checks_counts_sign_and_intervals():
    _, totals, counts = synthetic()
    estimates = native.oracle_estimates(totals, counts, seed=14, draws=32)
    overall = estimates.loc[estimates['stage'].eq('mix') & estimates['bucket'].eq('all')].iloc[0]
    assert overall['point'] == pytest.approx(-1 / 6)
    assert (overall['n'], overall['n_models_negative']) == (6, 1)
    oracle = estimates.assign(pair=native.PAIR, policy=native.ORACLE[0], reference=native.ORACLE[1])
    fallback = estimates.assign(pair=native.PAIR, policy=native.FALLBACK[0], reference=native.FALLBACK[1])
    paired = pd.concat([fallback, oracle], ignore_index=True)
    assert len(native.verify_effects(paired, estimates)) == 2 * len(estimates)
    for column in ('point', 'upper', 'n', 'valid_draws'):
        changed = paired.copy()
        changed.loc[len(fallback), column] += 1
        with pytest.raises(AssertionError, match=column):
            native.verify_effects(changed, estimates)


class TokenizerStub:
    def decode(self, ids, *, skip_special_tokens):
        words = {0: '', 621: 'ond', 6859: ' league', 2911: ' lower', 7: 'diam'}
        return ''.join(words[code] for code in ids)


def test_example_validates_target_cue_pair_masks_and_decoded_suffix():
    words = np.zeros(257, dtype=np.uint16)
    masks = {key: np.zeros((1, 256), dtype=bool) for key in native.BUCKETS}
    for position, cue, _, bucket in native.EXAMPLES:
        words[position:position + 2] = cue, native.TARGET_ID
        if cue == 621:
            words[position - 1] = 7
        for key in ('all', 'tail', bucket):
            masks[key][0, position] = True
        masks['tail_seen'][0, position] = bucket != 'tail_first'
    tokenizer = TokenizerStub()
    rows = list(native.example_tokens(words, masks, 0, tokenizer))
    assert [row['display_cue'] for row in rows] == ['diamond', 'lower', 'diamond']
    assert all(row['target_token'] == ' league' for row in rows)
    for position, code in ((89, 0), (126, 621), (87, 0)):
        changed = words.copy()
        changed[position] = code
        with pytest.raises(AssertionError):
            list(native.example_tokens(changed, masks, 0, tokenizer))
    masks['tail_linked'][0, 126] = True
    with pytest.raises(AssertionError):
        list(native.example_tokens(words, masks, 0, tokenizer))
