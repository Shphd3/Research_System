from textdata import *
from collections import defaultdict
import csv,json
obs={m:old(m) for m in models}
form=np.array([shape(i) for i in y])
freq=np.floor(np.log2(1+ref[y])).astype(int)
ind={'seen':counts(1,1).ravel()>0,'bigram':counts(2,1).ravel()>0}
w=csv.writer(open(L/'matched.csv','w'))
w.writerow('model group mode domain strata docs n1 n0 overlap mean1 mean0 difference lo hi'.split())
ex=[]
def estimate(m,key,mode,domain):
    t=ind[key]; data=obs[m]
    base=obs[models[1-models.index(m)]]['A'].ravel()
    eligible=(dom==domain if domain!='all' else np.ones(len(y),bool))
    if key=='bigram':eligible &= ind['seen']
    parts=defaultdict(lambda:[[],[]])
    for j in np.flatnonzero(eligible):
        if mode=='raw': f=()
        else:
            f=(dom[j],y[j]) if 'id' in mode else (dom[j],form[j],freq[j])
            if 'level' in mode:f+=(int(base[j]),)
        parts[f][int(t[j])].append(j)
    pairs=[(np.array(p),np.array(q),min(len(p),len(q))) for p,q in parts.values() if min(len(p),len(q))>=3]
    if not pairs:return
    g=(data['B']-data['A']).ravel()
    weight=sum(n for p,q,n in pairs)
    means=np.zeros(2); ns=np.zeros(2,int)
    influence=np.zeros(len(g)); use=np.zeros(len(g),bool)
    for p,q,n in pairs:
        for i,idx in enumerate((p,q)):
            use[idx]=True
            mu=g[idx].mean();means[i]+=mu*n/weight;ns[i]+=len(idx)
            influence[idx]=(2*i-1)*n/weight*(g[idx]-mu)/len(idx)
    gap=means[1]-means[0]
    inf=influence.reshape(-1,16).sum(1)
    samples=gap+noise@inf
    w.writerow([m,key,mode,domain,len(pairs),len(np.unique(doc[use])),ns[1],ns[0],weight,*np.round([*means[::-1],gap,*np.quantile(samples,[.025,.975])],8)])
    if m=='base' and key=='seen' and mode=='idlevel' and domain=='all':
        for p,q,n in pairs:
            for arr in [q,p]:
                for j in arr:
                    u,a=divmod(int(j),16)
                    if not decode(y[j]).strip().isalpha() or len(decode(y[j]).strip())<3:continue
                    ex.append(dict(row=u,slot=a,domain=dom[j],target=decode(y[j]),seen=bool(t[j]),prev=tok.decode(rows[u,116+a:129+a].tolist()),
                                   G=g[j],P_A=np.exp(-data['A'][u,a]),P_B=np.exp(-data['B'][u,a]),top_A=decode(data['top_A'][u,a]),top_B=decode(data['top_B'][u,a])))
noise=np.random.default_rng(122189).standard_normal((5000,len(rows)))
for m in models:
    for key in ind:
        for mode in ['raw','level','idlevel','id']:
            for d in ['all']+domains:estimate(m,key,mode,d)
(O/'examples.json').write_text(json.dumps(ex,ensure_ascii=False))
