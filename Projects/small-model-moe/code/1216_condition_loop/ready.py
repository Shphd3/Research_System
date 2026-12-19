"""Frozen development gates. Nothing learnt on confirmation changes the choice."""
from register import *
def e11(at,failed):
    root=ROOT/'e11/dev'/at
    assert (root/'DONE').exists()
    rows=[]
    for w in sorted((root/'dev').glob('*')):
        for d in sorted(w.iterdir()):
            r=jload(d/'done.json')
            assert r['end']==8192 and r['tokens']==524288
            z=jload(d/'result_8192.json')
            u=z['regular']
            eligible=(u['acc']>=.70 and u.get('evidence',0)>=.5 and z['rare']['branch']>=.5)
            rows.append(dict(seed=r['seed'],arm=d.name,acc=u['acc'],pair_B=u['branch'],pair_I=u['item'],evidence=u.get('evidence',''),rare_B=z['rare']['branch'],Jgate=eligible and d.name=='J'))
    assert len(rows)==32
    replay=[]
    for d in sorted((root.parent/failed/'dev').glob('*/*')):
        src=root/'dev'/d.parent.name/d.name
        if not (d/'done.json').exists():continue
        a,b=jload(d/'done.json'),jload(src/'done.json')
        item=dict(seed=a['seed'],arm=a['arm'],init=a['initial']==b['initial'],model=a['final']==b['final'],stream=a['digest']==b['digest'],updates=sha(d/'updates.csv')==sha(src/'updates.csv'))
        for panel in ('regular','rare'):
            for k in [1024,8192]:
                file=f'{panel}_{k}.npz'
                with np.load(d/file) as x,np.load(src/file) as y:
                    item[panel+str(k)]=all(np.array_equal(x[t],y[t]) for t in x.files)
        replay.append(item)
    csvfile(root.parent/'release'/at/'previous.csv',replay)
    csvfile(root.parent/'release'/at/'gate-table.csv',rows)
    n=sum(r['Jgate'] for r in rows)
    assert n>=3
    g=dict(ready=True,arms=['J','B','I','B4','I4'],source=str(root),worlds=4,n_qualified=n,decisions=[r for r in rows if r['arm']=='J'],replay=replay)
    immutable(ROOT/'registry/e11-confirm-gate.json',g)
    print('worlds',n,'completed repeats',len(replay),'model identical',sum(x['model'] for x in replay))
def swap(at,confirm,exp='e11'):
    arm='Both' if exp=='e13' else 'J'
    sources=[];refs=[]
    for stage,attempt in [('dev',at),('confirm',confirm)]:
        root=ROOT/exp/stage/attempt
        cert=jload(root.parent/'release'/attempt/'certificate.json')
        ref=f'ckpt_cl_{exp}_{stage}_20261216_{attempt}'
        assert ref in cert['outputs']
        source={z['path']:z['sha256'] for z in jload(ROOT/'registry'/f'{ref}.json')['members']}
        seeds=sorted(int(w.name) for w in (root/stage).iterdir())
        assert len(seeds)==(4 if stage=='dev' else 12)
        shas={f'{s}/{arm}':source[str(root/stage/str(s)/arm/'s8192.pt')] for s in seeds}
        sources.append(dict(src=str(root),stage=stage,seeds=seeds,arms=[arm],sha=shas))
        refs.extend([*cert['inputs'],ref])
    immutable(ROOT/f'registry/{exp}-swap-gate.json',dict(ready=True,sources=sources))
    (ROOT/f'registry/{exp}-swap-inputs.txt').write_text('\n'.join(refs)+'\n')
if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
