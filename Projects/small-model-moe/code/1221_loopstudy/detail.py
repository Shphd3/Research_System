"""Post-hoc accounting. T, U, and their paired contrast within each semantic stratum."""
from stats import *
o,l=map(Path,sys.argv[1:3])
doc=json.load(open(o/'vocab.json'));pan=doc['rows']
get=lambda k:np.array([p[k] for p in pan])
i=np.arange(len(pan));y=get('correct');g=get('g');q=get('q');phrase=get('phrase')
w={k:weights(k) for k in [12,36,48]}
res=[];examples=[];stored={}
def show(case,path,rows):
    z=rows[:,0].astype(float)
    t=z[i,y]-z[i,y^1];u=z[i^1,y]-z[i^1,y^1]
    choices=np.stack([y,y^1,y[i^1],y[i^1]^1],1)
    logits=z[i[:,None],choices];pref=logits.argmax(-1)
    ok=pref==0
    cat=pref<2
    if case in ('base-15259','nomix-15259','unet2-15259') and path in ['A','B','W8','F','source','sameV','H','D','E']:
        for j in [0,1,4,5,636,637,1966,1967]:
            examples.append(dict(case=case,path=path,id=j,text=pan[j]['text'],target=y[j],correct=int(ok[j]),pred=choices[j,pref[j]],T=t[j],U=u[j],
                                 **{'label'+str(k):v for k,v in zip(choices[j],logits[j])}))
    return dict(T=t,U=u,I=t-u,acc=ok*1.,cat=cat*1.,both=1.*(ok&ok[i^1]),nll=-logits[:,0],
                same_class_error=1.*(cat&~ok),other_class_error=1.*~cat,wrong_cue_appears=1.*(pref==2))
for case in ['base-15259','nomix-15259','unet2-15259','full-15259','base-6000']:
    x={k:show(case,k,r) for k,r in np.load(o/f'wide_{case}.npz').items()}
    for a,b in [('A','B'),('A','W8'),('B','W8'),('A','F'),('A','source'),('A','D'),('A','E'),('F','sameV'),('B','W7')]:
        x[a+'-'+b]={k:x[a][k]-x[b][k] for k in x[a]}
    for sub,mask in [('all',g>=0),('jobs',q==0),('things',q==1),('jobs_no_rel',(q==0)&(get('style')==0)),('jobs_name',(q==0)&(phrase==0)),('jobs_other',(q==0)&(phrase==1)),
                     ('things_except_hotel',(q==1)&(y//2!=5))]+[(f'pair{k}',y//2==k) for k in range(8)]:
        groups=np.unique(g[mask]);ng=len(groups)
        ids=np.stack([np.where(mask&(g==j))[0] for j in groups])
        for k,d in x.items():
            stats={m:v[ids].mean(1) for m,v in d.items()}
            stored[case,sub,k]=stats
            meta=dict(case=case,part=sub,path=k,n=int(mask.sum()),groups=ng)
            res+=ci(stats,w[ng],**meta,vs='within')
            if case!='base-15259' and k in ('A','B','A-B'):
                res+=ci({m:v-stored['base-15259',sub,k][m] for m,v in stats.items()},w[ng],**meta,vs='base-15259')
    for path in ['A-B','A-F','A-source','B-W8']:
        d={m:stored[case,'jobs',path][m]-stored[case,'things',path][m] for m in x[path]}
        stored[case,'jobs-things',path]=d
        meta=dict(case=case,part='jobs-things',path=path,n=3072,groups=48)
        res+=ci(d,w[48],**meta,vs='within')
        if case!='base-15259':res+=ci({m:v-stored['base-15259','jobs-things',path][m] for m,v in d.items()},w[48],**meta,vs='base-15259')
write(l/'specificity.csv',res);write(l/'counterexamples.csv',examples)
