import numpy as np
import pytest

import qk_data as data
import qk_order_data as order
from test_qk_data import aliases, table


def original_world():
    rng = np.random.default_rng(93504)
    pairs = data.make_pairs(rng)
    result = dict(pairs, alias_to_place=aliases(),
                  train_idx=np.arange(data.STEPS * data.BATCH).reshape(data.STEPS, data.BATCH))
    schedule = data.train_schedule(pairs, rng)
    x = np.broadcast_to(table(), (*schedule.shape, 45))
    train = data.encode(x, schedule, aliases(), pairs)
    result.update({f'train_{name}': value for name, value in train.items()})
    result['train_clean'] = train['y']
    result['train_y'], result['train_noise'] = data.corrupt(train['y'], rng)
    for split, color_shift in (('old', 4), ('tail', 8)):
        indices = np.broadcast_to(np.arange(data.EVAL_ROWS) * 16, (4, data.EVAL_ROWS)).copy()
        x = np.broadcast_to(table(shift=color_shift), (4, data.EVAL_ROWS, 45))
        for held in (False, True):
            panel = split + ('_held' if held else '_seen')
            values = data.encode(x, data.eval_pairs(pairs, held, rng), aliases(), pairs)
            result.update({f'{panel}_{name}': value for name, value in values.items()})
            result[panel + '_idx'] = indices.copy()
    return result


def test_class_maps_use_ordered_edges_and_signed_modulo():
    for seed in range(8):
        (sym, direction, null), triples = order.class_design(np.random.default_rng(seed))
        maps = np.stack((sym, direction, null)).reshape(3, 4, 4)
        np.testing.assert_array_equal(maps[:, np.arange(4), np.arange(4)], np.zeros((3, 4)))
        np.testing.assert_array_equal(sym.reshape(4, 4), sym.reshape(4, 4).T)
        directed = direction.reshape(4, 4)
        np.testing.assert_array_equal(directed, (4 - directed.T.astype(int)) % 4)
        assert directed[3, 0] == 1 and directed[0, 3] == 3 and directed[0, 2] == directed[2, 0] == 2
        np.testing.assert_array_equal(np.sort(triples.ravel()), order.EDGES)
        for lookup in (sym, direction, null):
            np.testing.assert_array_equal(np.sort(lookup[triples], axis=1), np.tile([1, 2, 3], (4, 1)))


def test_matched_world_is_reproducible_and_preserves_observations():
    original = original_world()
    variants, construction = order.build_world(original, 173101)
    repeated, repeated_construction = order.build_world(original, 173101)
    assert construction == repeated_construction
    common = original['train_e'] == 0
    noisy = original['train_noise']
    for result, duplicate in zip(variants, repeated, strict=True):
        assert result.keys() == duplicate.keys() == original.keys()
        for key in result:
            np.testing.assert_array_equal(result[key], duplicate[key])
            assert result[key].dtype == original[key].dtype, key
        np.testing.assert_array_equal(result['train_x'], variants[0]['train_x'])
        np.testing.assert_array_equal(result['train_y'][common | noisy], original['train_y'][common | noisy])
        np.testing.assert_array_equal(result['train_clean'][~noisy], result['train_y'][~noisy])
        ids = data.pair_ids(result['train_x'])
        np.testing.assert_array_equal(result['train_e'], result['pair_e'].ravel()[ids])
        assert not result['pair_held'].ravel()[ids].any()
        for start in range(data.WARM, data.WARM + data.MIX, 12):
            window = slice(start, start + 12)
            rare_count = np.unique(ids[window][~common[window]], return_counts=True)[1]
            np.testing.assert_array_equal(rare_count, np.full(72, 2))
        for panel in order.PANELS:
            prompt = data.pair_ids(result[f'{panel}_x'])
            reference = data.pair_ids(variants[0][f'{panel}_x'])
            np.testing.assert_array_equal(np.sort(prompt, axis=0), np.sort(reference, axis=0))
            np.testing.assert_array_equal(result[f'{panel}_x'][0], original[f'{panel}_x'][0])
            np.testing.assert_array_equal(result[f'{panel}_idx'], original[f'{panel}_idx'])
            function = result['pair_e'].ravel()[prompt]
            np.testing.assert_array_equal(function, np.broadcast_to(np.arange(4)[:, None], prompt.shape))
            _, labels = data.select_rows(result[f'{panel}_x'], aliases(), function)
            np.testing.assert_array_equal(result[f'{panel}_y'], labels)
    assert np.any(variants[0]['train_clean'] != variants[1]['train_clean'])
    assert np.any(variants[0]['train_clean'] != variants[2]['train_clean'])


def test_world_construction_rejects_training_and_old_table_overlap():
    original = original_world()
    for panel in ('old_seen', 'old_held'):
        original[f'{panel}_x'][..., 7:32:8] = original['train_x'][0, 0, 7:32:8]
    with pytest.raises(AssertionError, match='train.*old'):
        order.build_world(original, 173101)
