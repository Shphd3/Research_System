"""Distinguish changes of the data recipe from changes of the sampled world.
After registration only. Inspect all trajectories, not only successful ones.
"""
from measure import *
def compare(exp,dev,confirm):
    dst=OUT/f'{exp}_confirm_{confirm}'
    if exp.startswith('e1'):
        source=['common.py','data.py','experiment1.py','readout.py','e11data.py','e11.py']
        if exp in ('e12','e13'):source+=['e12data.py',exp+'.py']
        if exp=='e13':source+=['e13data.py']
    else:
        source=['common.py','acquisition/net.py','acquisition/streams.py','world.py','tiny.py','split.py','synthetic.py','e05data.py','e05model.py','e05.py']
        if exp=='e06':source+=['e06data.py','e06model.py','e06.py']
    rows=[];code=[];starts={};trajectories=[];digests=[]
    for stage,at in [('dev',dev),('confirm',confirm)]:
        src=ROOT/exp/stage/at
        verified(src)
        rel=src.parent/'release'/at
        for name in source:
            path=rel/name
            code.append(dict(stage=stage,file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if not exp.startswith('e1'):continue
        seq=sorted(d for d in (src/stage).iterdir() if d.is_dir())
        for w in seq:
            w0=int(w.name)
            for d in sorted(p for p in w.iterdir() if p.is_dir()):
                m=load(d/'done.json')
                raw=pd.read_csv(d/'updates.csv')
                assert raw.shape==(8192,5) and np.array_equal(raw.step,np.arange(1,8193))
                assert np.isfinite(raw.values).all()
                trajectories.append(hashlib.sha256(raw[['step','valid_tokens','lr']].to_numpy().tobytes()).hexdigest())
                early=load(d/'result_1024.json');late=load(d/'result_8192.json')
                prim=late['regular']
                if d.name in ('J','Both'):
                    assert m['initial']==starts.setdefault(w0,m['initial'])
                if d.name=='J':digests.append(m['digest'])
                rows.append(dict(stage=stage,world=w0,arm=d.name,init=m['initial'],updates=len(raw),tokens=raw.valid_tokens.iloc[-1],layout=trajectories[-1],
                 early=early['regular']['acc'],fit_n=late['train']['n'],fit=late['train']['acc'],mean_end=raw.ce.tail(100).mean(),
                 regular_n=prim['n'],acc=prim['acc'],rare=late['rare']['acc'],branch_reply_change=prim['branch_change'],object_reply_change=prim['item_change'],
                 same_both=prim['alias'],both_B=prim['branch'],both_I=prim['item']))
    c=store(dst,'snapshot_design',code)
    assert c.groupby('file').sha256.nunique().max()==1
    print(exp,'identical shared scientific sources',c.file.nunique())
    if exp.startswith('e1'):
        assert len(set(starts.values()))==16 and len(starts)==16
        assert len(set(digests))==16 and len(trajectories)==len(rows)
        assert len(set(trajectories))==1
        a=store(dst,'fit_check',rows)
        print('unique worlds',len(starts),'identical budgets and LR',len(rows))
        print(a[a.arm=='J'].groupby(['stage'])[['fit','acc','rare','branch_reply_change','object_reply_change']].mean().round(4))
if __name__=='__main__':compare(*sys.argv[1:])
