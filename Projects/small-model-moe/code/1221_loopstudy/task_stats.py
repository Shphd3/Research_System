"""Disjoint unit here is the hand-authored pair group. Keep both questions together."""
from stats import *
from functools import lru_cache
o,l=map(Path,sys.argv[1:3])
assert len(sys.argv[3:])==8 and len(set(sys.argv[3:]))==8,"expected 8 cases, source cases.sh"
main=sys.argv[3:]
widecases=['base-15259','nomix-15259','unet2-15259','full-15259','base-6000']
@lru_cache
def wt(n):
    return weights(n)
def summarize(wide):
    doc=json.loads((o/('vocab.json' if wide else 'cross.json')).read_text())
    panel=doc['rows'] if wide else doc;N=len(panel);i=np.arange(N)
    def data(k):return np.array([x[k] for x in panel])
    y,g,synt,phr,q,order=map(data,['correct','g','style','phrase','q','order'])
    assert np.array_equal(y[i^1],data('both')[i,1-q])
    if wide:
        subset={'all':i>=0,'jobs':q==0,'things':q!=0,'no_rel':synt==0,'relative':synt==1,'jobs_no_rel':(synt==0)&(q==0),'jobs_rel':(synt==1)&(q==0),
            'name':phr==0,'rename':phr!=0,'first':order==q,'last':order!=q}
        subset.update({f'pair{j}':y//2==j for j in range(8)})
        cases=widecases
    else:
        subset={'all':i>=0,'career_car':g<16,'craft_art':g>=16,'match':(i>=2048)==phr,'mismatch':(i>=2048)!=phr}
        subset.update({f'pair{j}':y//2==j for j in range(4)})
        cases=main
    rows=[];diff=[];complete=True
    A={};index={}
    for name,mask in subset.items():
        groups=np.unique(g[mask])
        groupindex=np.stack([np.where(mask&(g==gid))[0] for gid in groups])
        index[name]=groupindex
    for case in cases:
        f=o/(('wide_' if wide else 'task_')+case+'.npz')
        if not f.exists():complete=False;continue
        v=dict(np.load(f))
        if not wide:
            cross=dict(np.load(o/f'cross_{case}.npz'))
            assert max(abs(cross[k]-v[k]).mean() for k in 'AB')<1e-4
            v.update({k:cross[k] for k in ['W7','W8','N7','N8']})
        for a in ([0] if wide else [0,1]):
            metrics={}
            for k,d in v.items():
                z=d[:,a].astype('f8')
                t=z[i,y]-z[i,y^1]
                u=z[i^1,y]-z[i^1,y^1]
                opts=np.stack([y,y^1,y[i^1],y[i^1]^1],1)
                rank=z[i[:,None],opts]
                ok=(rank[:,0]>rank[:,1:].max(1))
                cat=(rank[:,:2].max(1)>rank[:,2:].max(1))
                metrics[k]=np.stack([t,u,t-u,1.*ok,1.*(ok&ok[i^1]),-z[i,y],1.*cat,1.*(cat&cat[i^1])],1)
            labels=['T','U','I','acc','both','word_ce','cat','cat_both']
            for k in ['B','W7','W8','F','H','sameV','source','V0','G','E','D','drop0']:
                if k in metrics:metrics['A-'+k]=metrics['A']-metrics[k]
            for k in ['F','source','sameV','H','D','B']:
                if k not in metrics:continue
                for ref in (['sameV','B'] if k!='B' else ['W7','W8']):
                    metrics[k+'-'+ref]=metrics[k]-metrics[ref]
            paths=list(metrics)
            stack=np.stack(list(metrics.values()),1)
            for cat,idx in index.items():
                groupvec=stack[idx].mean(1)
                ng=len(groupvec)
                # same groups in every architecture
                A[case,a,cat]=dict(zip(paths,groupvec[:,:,2].T))
                col={p+' '+m:groupvec[:,j,k] for k,m in enumerate(labels) for j,p in enumerate(paths) if cat=='all' or (m in ['I','acc'] and p in ['A','B','A-B','A-F','A-source','A-W8','B-W8','F-sameV','A-D','A-E'])}
                out=ci(col,wt(ng),case=case,lex=a,part=cat,n=idx.size,groups=ng)
                for r in out:r['path'],r['measure']=r['measure'].split()
                rows+=out
            print('wide' if wide else 'first',case,a,' '.join(s+'=%.4f'%A[case,a,'all'][s].mean() for s in ['A','B','A-B','A-F','A-source','F-sameV','B-W8']),flush=True)
    for case in ['nomix-15259','unet2-15259','full-15259']:
        for a in ([0] if wide else [0,1]):
            for cat,idx in index.items():
                if (case,a,cat) not in A:continue
                c=A[case,a,cat];b=A['base-15259',a,cat]
                diff+=ci({k:c[k]-b[k] for k in ['A','A-B','A-W8','B-W8','A-F','A-source']},wt(len(idx)),case=case,vs='base-15259',lex=a,part=cat,n=idx.size,groups=len(idx))
    if rows:
        prefix='generalization' if wide else 'task_policy'
        write((l if complete else o)/(prefix+'.csv'),rows)
        write((l if complete else o)/(prefix+'_diff.csv'),diff)
for wide in [False,True]:summarize(wide)
