"""Retrospective checks of the crossed effect. No more model calls or parameter choice."""
from stats import *
from functools import lru_cache
o,l=map(Path,sys.argv[1:3])
p=json.load(open(o/'vocab.json'))['rows']
q,y,g,style,phrase,order=[np.array([r[k] for r in p]) for k in ('q','correct','g','style','phrase','order')]
i=np.arange(len(q))
assert np.array_equal(i[g==47],np.arange(3008,3072))
opt=np.stack([y,y^1,y[i^1],y[i^1]^1],1)
def score(z):
    z=z.astype(float)
    t=z[i,y]-z[i,y^1]
    u=z[i^1,y]-z[i^1,y^1]
    ok=z[i[:,None],opt].argmax(-1)==0
    return np.stack([t-u,t,ok,z[i,y]],-1)
@lru_cache(None)
def getw(n):return weights(n)
res=[]; pergroup=[]
for case in ['base-15259','nomix-15259','unet2-15259','full-15259','base-6000']:
    f=np.load(o/('carry_'+case+'.npz'));m={}
    for key in ['b','d','both','old','direct','late']:
        m[key]=score(f['s_'+key])-score(f['o_'+key])
    m['A-B']=score(f['A'])-score(f['B'])
    m['d-b']=m['d']-m['b']
    m['Q8-Q7']=m['both']-m['old']
    m['raw_d-b']=score(f['o_b'])-score(f['o_d'])
    m['interaction']=m['both']-m['b']-m['d']
    m['late-direct']=m['late']-m['direct']
    dimensions=['I','T','acc','loss_increase']
    # A positive loss_increase in the primary s-o contrast denotes damage from changing the subject.
    strata={'all':i>=0,'no_rel':style==0,'rel':style==1,'same_term':phrase==0,'renamed':phrase==1,'job_first':order==0,'job_last':order==1}
    for j in range(4):
        strata['occupation'+str(j)]=(g//12==j)
        strata['other'+str(j)]=((g//12+g%12)%4==j)
    for label,flag in strata.items():
        gid=np.unique(g[flag]);n=len(gid)
        groups={}
        for target in [0,1]:
            ix=np.stack([np.where(flag&(g==h)&(q==target))[0] for h in gid])
            groups[target]={key:d[ix].mean(1) for key,d in m.items()}
            if label=='all':
                for row,h in enumerate(gid):
                    pergroup.append(dict(case=case,group=h,type=['jobs','things'][target],**{key+'_'+dim:d[row,j] for key,d in groups[target].items() for j,dim in enumerate(dimensions)}))
        groups[2]={k:groups[0][k]-groups[1][k] for k in m}
        for subject,z in groups.items():
            part=['jobs','things','jobs_minus_things'][subject]
            a={k+'|'+dim:d[:,j] for k,d in z.items() for j,dim in enumerate(dimensions)}
            for row in ci(a,getw(n),case=case,part=part,subset=label,groups=n,pairs=int(flag.sum()/2)):
                key=row['measure'];row['positive_groups']=int((a[key]>0).sum())
                row['effect'],row['measure']=key.split('|')
                res.append(row)
write(l/'carry_detail.csv',res)
write(l/'carry_by_group.csv',pergroup)
