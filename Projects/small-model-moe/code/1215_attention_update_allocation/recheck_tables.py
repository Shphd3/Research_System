"""Recompute headline contrasts from the portable CSV tables. Python 3 standard library only."""
from pathlib import Path
from itertools import product
from statistics import mean
from math import isfinite
import csv,sys,hashlib

D=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'tables'
def read(file,**where):
    with (D/(file+'.csv')).open(encoding='utf-8-sig',newline='')as f:
        return [r for r in csv.DictReader(f)if all(r[k]==str(v) for k,v in where.items())]
def check(x,number,eps=.000001):
    if not isfinite(x)or abs(x-number)>eps:raise AssertionError((x,number))
def paired(tbl,by,method,first,second,col,**criteria):
    def take(key):
        x=read(tbl,**criteria,**{method:key})
        t={int(r[by]):float(r[col]) for r in x}
        assert len(t)==len(x)>0
        return t
    a,b=take(first),take(second)
    assert sorted(a)==sorted(b)
    return [a[i]-b[i]for i in sorted(a)]
def verify():
    p=D.parent/'SHA256SUMS'
    if p.exists():
        k=0
        for row in p.read_text().splitlines():
            sha,rel=row.split('  ',1)
            assert hashlib.sha256((D.parent/rel).read_bytes()).hexdigest()==sha,rel
            k+=1
        print('SHA256 OK',k)
    pc={r['group']:r for r in read('analysis_pc-r1/activation',pc=2)}
    white=int(pc['whitespace']['hits'])/int(pc['all']['hits'])
    assert int(pc['all']['hits'])==59689
    print('P1 whitespace given strong PC2',f'{white:.4%}')
    p,=read('reviews/pc2_packs',panel='P2_only')
    assert int(p['positions'])==2063
    check(float(p['drop'])-float(p['random']),.056809)
    print('P2 excluding repeats',p['net'])
    a=read('matrix')
    assert len(a)==len(set((x['block'],x['rule'],x['common'])for x in a))==120
    assert sum(x['synthetic']=='measured'for x in a)==68
    assert sum(x['natural']=='measured'for x in a)==30
    assert sum(bool(x['q_net_gain'])for x in a)==12
    print('Q/R matrix rows',len(a),'fields',len(a[0]))
    s,=read('real_results/sham',block='v',arm='dense',later_steps=4)
    check(float(s['total_gain'])-float(s['common_only']),.102262,.00001)
    print('R4 V net',s['net'])
    for title,tab,unit,rule,col,cfg,target in [
      ('S1','synthetic_results/syn-r2_arms','seed','mode','end_tail',{'block':'o'},.20651),
      ('N1','ntp_results/test_arms','rank','rule','all',{},.000105)]:
        v=[paired(tab,unit,rule,'equal','a0',col,form='split',definition=k,**cfg)for k in 'FEST']
        dif=[mean(row)for row in zip(*v)]
        assert len(dif)==4
        check(mean(dif),target,.000005)
        print(title,'equal minus a0',round(mean(dif),7),'wins',sum(x<0 for x in dif),'/ 4')
    s3=read('reviews/memory_s3_worlds',group='absent',arm='value')
    for k,acc in [('origin',.4481),('top1',.4859),('cal1',.6446),('replay8',.5984)]:
        t=[v for v in s3 if v['method']==k]
        assert len(t)==16 and sum(int(v['n'])for v in t)==509
        if k=='cal1':assert sum(int(v['recover'])for v in t)==87
        a=mean(float(v['new_acc'])for v in t)
        check(a,acc,.00006)
        print('S9',k,f'{a:.2%}')
    n3=paired('native_results/test_arms','rank','arm','wordCal','read','all')
    check(mean(n3),-.002504)
    assert max(n3)<0
    print('N3 wordCal minus read',round(mean(n3),7))
    u=read('reviews/word_streams',panel='all')
    def ll(k):
        vs=[r for r in u if r['arm']==k]
        assert len(vs)==4
        return sum(float(v['nll'])for v in vs)/sum(int(v['n'])for v in vs)
    check(ll('wordCal')-ll('read'),-.002850,.000002)
    for k in ['roll_mod','roll_gate','read']:
        print('N8',k,'minus wordCal',round(ll(k)-ll('wordCal'),7))
    grid=read('reviews/guard_grid')
    choices=read('reviews/guard_picks')
    assert len(choices)==56
    for q in choices:
        group=[v for v in grid if v['stream']==q['stream']and v['k']==q['arm']]
        t={(float(v['s']),float(v['a'])):v for v in group}
        xy=list(product([0,.125,.25,.5,1.],repeat=2)) if q['mode'].startswith('split')else[(a/24,a/24)for a in range(25)]
        opts=[p for p in xy if q['mode'].endswith('web')or max(float(t[p][k])for k in ('tail','common'))<=.01]
        sel=min(opts,key=lambda p:(float(t[p]['web']),sum(p),*p))
        assert sel==(float(q['s']),float(q['a'])) and len(opts)==int(q['n_allowed'])
    n9=paired('reviews/guard_runs','stream','mode','split_guard','tied_guard','web',arm='wordCal')
    for x in read('reviews/guard_runs',arm='wordCal'):
        if x['mode']in ('split_guard','tied_guard'):assert max(float(x['common']),float(x['tail']))<=.01
    check(mean(n9),-.005107)
    assert sum(x<0 for x in n9)==2
    print('N9 split minus tied',round(mean(n9),7),'wins 2 / 4')
    print('OK')
if __name__=='__main__':verify()
