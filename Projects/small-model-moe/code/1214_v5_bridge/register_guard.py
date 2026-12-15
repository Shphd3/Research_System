"""Read-only sensitivity to public harm tolerance. See pre-analysis note in exploration log."""
from register_followup import *
registry['tolerance']=(2,'analysis','E06 逐题退步数量上限与关系异质性',[ident('rate_test')],'servingLimits servingReadback',
    'serving_limits.py register_guard.py match_stats.py mixed_stats.py','Retrospective sweep from zero to 66 tolerated public losses over 0.1. Main criterion 3. Exact match on all 64 tuples.','same-rate.md')
if __name__=='__main__':
    d=WORK/'servingReadback';d.mkdir(exist_ok=True)
    from pathlib import Path
    import os
    cards=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
    proof={q.name:sha(q) for q in (WORK/'servingLimits').glob('*.csv')}
    assert len(proof)==3 and all(sha(cards/('qa3-'+k))==h for k,h in proof.items())
    if not (d/'verified.json').exists():dump(d/'verified.json',proof)
    make('tolerance')

