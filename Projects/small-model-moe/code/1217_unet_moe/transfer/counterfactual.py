"""Reuse state outputs from the *same* model. No retraining with the held-out labels."""
from paired import HOME, TAIL, table, write, np, sha, read, sys, Path
import shutil,torch,json
def run(tag):
    rows, cfg = table(tag)
    output=HOME/'transfer'/('remove_'+tag)
    output.mkdir(parents=True)
    stats=[]
    for v in rows:
        a,m,w=v['cell'],v['mode'],v['world']
        f=HOME/tag/'train'/f'w{w}_{a}_{m}'
        manifest=read(f/'metrics.json')
        with np.load(HOME/'inputs'/cfg['data']/f'w{w}.npz') as t:
            p,x=t['test_plan'],t['test_raw']
            y=t[a][p,x]
            change=t['role_'+a][p,x].astype(bool)
            i=p>=4
            seen=t['allowed'][p-4,x]
        groups=dict(old=~i,seen=i&seen,zero=i&~seen,zero_modify=i&~seen&change,zero_base=i&~seen&~change)
        pts=torch.load(f/'final.pt',map_location='cpu',weights_only=False)['outputs']
        for s,t in pts.items():
            for label,b in groups.items():
                r=t['pred'][b]==y[b]
                c=t['coarse_pred'][b]==y[b]
                g=t.get('hard_pred',t['pred'])[b]==y[b]
                h=t.get('coarse_hard_pred',t['coarse_pred'])[b]==y[b]
                assert r.mean()==manifest['eval'][s][label]
                stats.append(dict(mode=m,world=w,reader=v['reader'],cell=a,at=s,scope=label,n=len(r),
                                final=r.mean(),raw=c.mean(),improve=((~c)&r).sum(),hurt=(c&~r).sum(),
                                raw_nll=t['coarse_nll'][b].mean(),final_nll=t['nll'][b].mean(),
                                hard=g.mean(),hard_raw=h.mean()))
    write(output/'change.csv',stats)
    shutil.copyfile(__file__,output/'counterfactual.py')
    (output/'receipt.json').write_text(json.dumps(dict(manifest=sha(HOME/tag/'manifest.json'),
        inputs=cfg['digest'],table=sha(output/'change.csv'),script=sha(output/'counterfactual.py'))))
    for m in sorted(set(v['mode'] for v in stats)):
        def one(k,s):
            r=[x for x in stats if x['mode']==m and x['cell']=='c1n1' and x['at']==k and x['scope']==s]
            return [round(np.mean([x[y] for x in r])*100,2) for y in ('raw','final','hard')]+[sum(int(x[y]) for x in r) for y in ('hurt','improve','n')]
        print(m,one('x16','seen'),one('x16','zero_modify'))
if __name__=='__main__':
    run(sys.argv[1])

