from itertools import product

import numpy as np
import pandas as pd
import pytest

from s3_verdict import ARMS, CELLS, holm, verify_pairing


@pytest.fixture
def worlds():
    compact = {'cap_cuv_5', 'cap_craw_5', 'aux_cuv_5', 'par_cuv_5', 'unb_cuv_5', 'mean_cuv_5'}
    rows = []
    for offset, sibling, cell, arm in product(range(24), range(4), CELLS, ARMS):
        family = 36101 + offset
        world = family * 10 + sibling
        mode = arm.split('@')[0]
        head = 8192 if arm in compact else 0
        modified = 11 if offset == 0 and sibling < 3 else 10
        rows.append(dict(arm=arm, mode=mode, lr=.0015 if arm == 'flat@0.0015' else .003,
                         world=world, family=family, sibling=sibling, cell=cell,
                         params=74752, head=head, init=f'{family}:{head}',
                         target_hash=f'target:{world}', reader='reader', stream=f'stream:{family}',
                         old_hash=f'{family}:{arm}:{cell[-1]}', pre_den=8192, seen_den=1536,
                         zero_den=512, change_den=modified * 32))
    return pd.DataFrame(rows)


def test_serial_cap_shares_initialization_with_other_arms_without_fast_parameters(worlds):
    verify_pairing(worlds)


@pytest.mark.parametrize('arm', ['serial_cap', 'cap_cuv_5'])
def test_rejects_an_arm_with_a_different_initialization_in_its_family_and_head_group(worlds, arm):
    selected = worlds['arm'].eq(arm) & worlds['family'].eq(36101)
    worlds.loc[selected, 'init'] = 'different'
    with pytest.raises(AssertionError, match='initialization differs'):
        verify_pairing(worlds)


@pytest.mark.parametrize(('arm', 'head'), [('serial_cap', 8192), ('cap_cuv_5', 0)])
def test_rejects_misreported_head_even_with_matching_group_initialization(worlds, arm, head):
    selected = worlds['arm'].eq(arm)
    worlds.loc[selected, 'head'] = head
    worlds.loc[selected, 'init'] = worlds.loc[selected, 'family'].astype(str) + f':{head}'
    with pytest.raises(AssertionError, match='head count differs'):
        verify_pairing(worlds)


def test_holm_restores_input_order_and_handles_endpoints_ties_and_cap():
    np.testing.assert_allclose(holm([.04, .03, .01, 0., 1.]), [.09, .09, .04, 0., 1.])
    np.testing.assert_allclose(holm([.7, .1, .1, .9]), [1., .4, .4, 1.])


@pytest.mark.parametrize('p', [-.001, 1.001, np.nan, np.inf])
def test_holm_rejects_values_outside_probability_bounds(p):
    with pytest.raises(AssertionError):
        holm([.02, p])
