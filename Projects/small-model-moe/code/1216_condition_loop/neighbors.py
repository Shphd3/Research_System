"""E08 H53, exploratory. Within-target comparisons across the three random partitions."""
from measure import *
from score_prefix import LABELS,FIX,RULES
def main(at):
    root=ROOT/'e08/confirm'/at;verified(root)
    dest=OUT/f'e08_neighbors_confirm_{at}';dest.mkdir(exist_ok=True)
    rows=[]
    for w in range(2026123101,2026123113):
        src=ROOT/'inputs/e08_confirm'/f'{w}.npz'
        assert hashlib.sha256(src.read_bytes()).hexdigest()==load(src.parent/'manifest.json')[src.name]
        z=np.load(src);seq=z['joint']//4;rare=np.sort(seq[0,:,0])
        old=np.setdiff1d(np.arange(192),rare)
        count=np.bincount(seq.ravel(),minlength=192)
        assert np.all(count[rare]==64) and np.all(count[old]>0) and len(old)==150
        for vi,rule in enumerate(RULES):
            f=np.load(root/'confirm'/str(w)/rule/'measure.npz')
            truth=z['bank'][vi,:,3,12]
            for arm in ['Rand1','Rand2','Rand3']:
                g=z['groups'][FIX.index(arm)]
                assert np.array_equal(np.eye(12)[g],f['final'][FIX.index(arm)])
                ok=f['history'][LABELS.index(arm),1:,:,2]==truth
                for i in rare:
                    regs=old[old%16==i%16]
                    assert len(set(truth[regs]))==1 and truth[i]!=truth[regs[0]]
                    reg=regs[g[regs]==g[i]]
                    exc=rare[(rare%16==i%16)&(rare!=i)&(g[rare]==g[i])]
                    kind=['clean','old','rare','both'][int(len(reg)>0)+2*int(len(exc)>0)]
                    good=ok[:,i]&ok[:,regs].all(1)
                    end=np.flatnonzero(good[2:]&good[1:-1]&good[:-2])+3
                    rows.append(dict(world=w,rule=rule,arm=arm,cell=i,kind=kind,regular=len(reg),exceptions=len(exc),
                        different=int((truth[exc]!=truth[i]).sum()),old_seen=count[reg].sum(),all_seen=count[g==g[i]].sum(),
                        wait=int(end[0]) if len(end) else 65,stable=int(good[-3:].all())))
    raw=store(dest,'assignments',rows)
    keys=['world','rule','arm','cell']
    held=pd.read_csv(OUT/f'e08_confirm_{at}/cells.csv')
    held=held[held.arm.isin(raw.arm.unique())]
    assert raw.merge(held,on=keys+['wait','stable'],validate='one_to_one').shape[0]==len(raw)==len(held)==3024
    cols=['wait','stable','old_seen','all_seen']
    tab=raw.groupby(['world','rule','cell','kind'])[cols].mean()
    items=[]
    for kind in ['old','rare']:
        ref=tab.xs('clean',level='kind');contrast=tab.xs(kind,level='kind')
        p=ref.add_suffix('_clean').join(contrast,how='inner').reset_index()
        p['kind']=kind;p['delay']=p.wait-p.wait_clean;p['loss_pp']=100*(p.stable_clean-p.stable)
        items.append(p)
    cells=store(dest,'matched',pd.concat(items,ignore_index=True))
    groups=cells.groupby(['world','rule','kind'])
    worlds=store(dest,'worlds',groups.mean(numeric_only=True).drop(columns='cell').assign(n=groups.size()).reset_index())
    out=[]
    for (rule,kind),h in worlds.groupby(['rule','kind']):
        for field in ['delay','loss_pp']:
            v=h[field].to_numpy()
            lo,hi=np.quantile(np.random.default_rng(121653).choice(v,(20000,len(v))).mean(1),[.025,.975])
            out.append(dict(rule=rule,kind=kind,metric=field,count=h.n.sum(),n=len(h),mean=v.mean(),low=lo,high=hi,
                       pos=(v>0).sum(),priority=(field=='delay' and kind=='old' and len(v)==12 and v.mean()>=2 and (v>0).sum()>=10 and lo>0)))
    print(store(dest,'tests',out).round(4).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
