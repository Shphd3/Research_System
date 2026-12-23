"""S10. One row per group, side & fact crossings balanced. Paired bootstrap intervals."""
from stats import *
def summarize(o,l):
    p=json.load(open(o/'vocab.json'))['rows']
    col=lambda k:np.array([r[k] for r in p])
    q=col('q');g=col('g');y=col('correct')
    i=np.arange(len(p));idx=i[:,None]
    opts=np.stack((y,y^1,y[i^1],y[i^1]^1),-1)
    assert (g==i//64).all()
    wt=weights(48)
    output=[];design=[]
    for case in ['base-15259','nomix-15259','unet2-15259','full-15259','base-6000']:
        f=np.load(o/('carry_'+case+'.npz'))
        m={}
        design.extend(ci({k[4:]:f[k].astype(float).reshape(48,-1).mean(1) for k in f if k.startswith('aux_')},wt,case=case))
        labels=['T','U','I','acc','both','nll']
        for name,z in f.items():
            if name.startswith('aux_'):continue
            z=z.astype(float)
            a=z[i,y]-z[i,y^1];u=z[i^1,y]-z[i^1,y^1]
            ok=z[idx,opts].argmax(-1)==0
            m[name]=np.stack([a,u,a-u,ok,ok&ok[i^1],-z[i,y]],1)
        for j in ('s','o'):
            m[j+'_random']=np.mean([m.pop(j+'_rnd'+str(k)) for k in range(4)],axis=0)
            m[j+'_interact']=m['A']-m[j+'_b']-m[j+'_d']+m[j+'_both']
        for key in 'old b d both angle size random direct late interact'.split():
            m['same-other_'+key]=m['s_'+key]-m['o_'+key]
            m['A-other_'+key]=m['A']-m['o_'+key]
        for a,b in [('b','d'),('angle','random'),('angle','size'),('late','direct'),('both','old')]:
            m[a+'-vs-'+b]=m['same-other_'+a]-m['same-other_'+b]
        m['A-B']=m['A']-m['B']
        for part,mask in [('all',q>=0),('jobs',q==0),('things',q==1)]:
            cols={k+'|'+lbl:t[mask,j].reshape(48,-1).mean(1) for k,t in m.items() for j,lbl in enumerate(labels)}
            for r in ci(cols,wt,case=case,part=part,n=mask.sum(),groups=48):
                r['effect'],r['measure']=r['measure'].split('|')
                output.append(r)
    write(l/'carry_effects.csv',output)
    write(l/'carry_checks.csv',design)
if __name__=='__main__':summarize(*map(Path,sys.argv[1:3]))
