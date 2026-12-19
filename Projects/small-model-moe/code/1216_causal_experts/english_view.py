"""Write the offline A16 intervention viewer from named, verified data only."""
import csv
import json
from pathlib import Path
import sys
from util import ROOT,HERE,sha
from real_results import verify


def build(folder):
    src=ROOT/'a16_pilot_summary'
    verify(src)
    samples=json.loads((folder/'english_cases.json').read_text())
    assert len(samples)==6
    for pair in samples:
        a,b=pair['items']
        assert a['last']==b['last'] and a['doc']!=b['doc']
        for u in (a,b):
            assert len(u['q'])==8 and abs(sum(u['q'])-1)<1.e-5
            assert len(u['nll'])==len(u['aligned'])==21
            assert abs(u['nll'][0]-u['aligned'][0])<1e-5
            assert u['context'].endswith(u['last'])
    stats=list(csv.DictReader(open(src/'stats.csv')))
    selected=[r for r in stats if r['group'] in ('x_all','x_first_tail') and r['metric'] in ('swap','swap_scale')]
    assert len(selected)==8
    bundle=json.dumps(dict(samples=samples,table=selected),ensure_ascii=False).replace('</','<\\/')
    page=(HERE/'english_view.tpl').read_text()
    assert page.count('@@DATA@@')==1
    (folder/'english.html').write_text(page.replace('@@DATA@@',bundle))
    import shutil
    shutil.copy(src/'stats.csv',folder/'english_summary.csv')
    print(sha(folder/'english.html'))


if __name__=='__main__':build(Path(sys.argv[1]))

