"""Generate a static, fully offline intervention viewer from the sealed S14/S17/S19 outputs."""
from util import *
from real_results import verify
import sys,csv
def build(dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    checks={}
    for name in ['s14_example','s17_summary','s19']:
        verify(ROOT/name)
        checks[name]=sha(ROOT/name/'manifest.json')
    demo=json.load(open(ROOT/'s14_example/demo.json'))
    worlds=list(csv.DictReader(open(ROOT/'s19/worlds.csv')))
    orig=list(csv.DictReader(open(ROOT/'s17_summary/worlds.csv')))
    assert len(worlds)==16
    data=[]
    for w in range(31,39):
        result={}
        for flag,kind in [('operator','routed'),('nonlinear','shared')]:
            a,=[r for r in worlds if int(r['world'])==w and ('_'+flag+'_') in r['arm']]
            b,=[r for r in orig if int(r['world'])==w and a['arm']==r['arm']]
            assert float(a['original_old'])==float(b['odd'])
            result[kind]={k:round(4096*float(v)) for k,v in a.items()if k not in ('world','arm')}
        data.append(result)
    assert sum(d['routed']['only_ratio_new'] for d in data)==31870
    assert sum(d['shared']['only_memory_new'] for d in data)==31331
    out=dict(demo=demo,worlds=data,parents=checks)
    j=json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=(HERE/'case_template.html').read_text()
    assert html.count('@@MEASURED@@')==1
    (dest/'case.html').write_text(html.replace('@@MEASURED@@',j))
    for p,q in [('s19/worlds.csv','case_worlds.csv'),('s14_example/demo.json','case_predictions.json')]:
        shutil.copy(ROOT/p,dest/q)
    print('viewer',dest,sha(dest/'case.html'))
if __name__=='__main__':build(sys.argv[1])
