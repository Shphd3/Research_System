"""Technical guardrails for the SS3 baseline confirmation ledger."""
import itertools

import pandas as pd
import pytest

from ss3_confirm_checks import CELLS,KIND,design,timing


def ledger():
    families = [36101]
    modes = ('flat',)
    data = dict(kind=KIND,split='confirmation',families=families,reader='frozen')
    spec = dict(**data,data='ss_v3',modes=modes,cells=CELLS,lr=.0015,readers=[354432]*3)
    rows = [dict(family=f,sibling=b,w=10*f+b,cell=c,mode=m,name=f'w{10*f+b}_{c}_{m}')
            for f,b,c,m in itertools.product(families,range(4),CELLS,modes)]
    return data,spec,rows,families,'confirmation',modes,.0015


def test_exact_family_product():
    args = ledger()
    design(*args)
    args[2].reverse()
    design(*args)


@pytest.mark.parametrize('change',['omitted','replaced','repeated','lr','reader','world','name','modes'])
def test_missing_duplicate_or_mispaired_runs_fail(change):
    args = ledger()
    _,spec,rows = args[:3]
    if change=='omitted':rows.pop()
    if change=='replaced':rows[-1]=rows[0]
    if change=='repeated':rows.append(rows[0])
    if change=='lr':spec['lr']=.003
    if change=='reader':spec['reader']='mismatch'
    if change=='world':rows[0]['w']+=1
    if change=='name':rows[-1]['name']=rows[0]['name']
    if change=='modes':spec['modes']=('flat0',)
    with pytest.raises(AssertionError):
        design(*args)


def test_pretest_failure_stays_in_total_time_and_denominator():
    base = dict(tag='run',mode='flat',tokens=100,peak_allocated=1,params=74752,linear_macs=11)
    rows = [dict(base,updates_seconds=2,all_seconds=3,warm=.89,warm_eligible=False),
            dict(base,updates_seconds=1,all_seconds=2,warm=.98,warm_eligible=True)]
    row = timing(pd.DataFrame(rows)).iloc[0]
    assert row.n==2 and row.warm_passed==1 and row.warm_min==.89
    assert row.answers_per_train_second==pytest.approx(200/3)
    assert row.answers_per_branch_second==40

