"""Article or independent clue-group paired percentile bootstrap. All splits separate."""
import numpy as np, os,csv,sys,json
from functools import lru_cache
from pathlib import Path
out=Path(os.environ['EV_OUT']);log=Path(os.environ['EV_LOG'])
def rows(file):
    with open(file) as fd:return list(csv.DictReader(fd))
def dump(name,records):
    with open(log/name,'w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
@lru_cache(maxsize=4)
def weights(n):
    r=np.random.default_rng(122222+n)
    cnt=r.multinomial(n,np.full(n,1/n),size=5000)
    return np.concatenate([np.full((1,n),1/n),cnt/n],axis=0)
class Table:
    def __init__(self,case,split,n,targets):
        self.case=case;self.split=split;self.n=n;self.total=targets;self.store={};self.rows=[]
    def add(self,key,x,den=None):
        def flat(a):return np.asarray(a,dtype=np.float64).reshape(self.n,-1).mean(1)
        self.store[key]=(flat(x),flat(den) if den is not None else np.ones(self.n))
    def finish(self):
        keys=list(self.store)
        a=np.stack([self.store[k] for k in keys],2).transpose(1,0,2)
        v=(weights(self.n)@a.reshape(self.n,-1)).reshape(-1,2,len(keys))
        with np.errstate(invalid='ignore',divide='ignore'):q=v[:,0]/v[:,1]
        lim=np.quantile(q[1:],[.025,.975],axis=0)
        r=[]
        for i,k in enumerate(keys):
            r.append(dict(case=self.case,split=self.split,groups=self.n,targets=self.total,metric=k,est=round(float(q[0,i]),15),lo=round(float(lim[0,i]),15),hi=round(float(lim[1,i]),15),n_positive=int((a[:,0,i]>0).sum())))
        self.rows=r
        return r
def store_report(case,tag):
    f=out/f'{case}_store_{tag}.npz'
    with np.load(f) as tmp:z={k:tmp[k].astype(float) for k in tmp.files}
    base=z['native']
    table=Table(case,tag,len(base),base.size)
    add=table.add
    add('native',base)
    labels=[k[3:] for k in z if k.startswith('ce_')]
    def rt(k):return sum(z[f'R{t}_'+k] for t in [7,8,9])
    for k in labels:
        add('loss_'+k,z['ce_'+k]-base)
        add('F_'+k,z['F_'+k],z['F_ref'])
        add('R_'+k,rt(k),rt('ref'))
        add('Rall_'+k,rt(k),rt('all'))
        if 'D_'+k in z:
            add('Denergy_'+k,z['D_ref']-z['D_'+k],z['D_ref'])
            add('delta_energy_'+k,z['F_block']-z['F_'+k],z['F_block'])
            add('recovered_'+k,z['ce_block']-z['ce_'+k],z['ce_block']-base)
            add('gap_'+k,z['ce_'+k]-base-.1*(z['ce_block']-base))
    for left,right in [('F4','joint'),('simple','joint'),('simple128','joint128'),('F4','joint128'),('joint','fixed'),('joint','doc'),('joint','block'),('doc','block'),('shift','block'),('wrong','block'),('block','truth'),('block','D16'),('D16','delta16'),('D16','gradient16'),('D16','random16')]:
        add(left+'_vs_'+right,z['ce_'+left]-z['ce_'+right])
    add('global_fraction',z['ce_joint']-z['ce_doc'],z['ce_joint']-z['ce_block'])
    for t in [4,7]:
        add(f'd{t}_predF',z[f'd{t}e'],z[f'd{t}f'])
        add(f'd{t}_blockF',z[f'd{t}d'],z[f'd{t}f'])
        for j in list(range(3))+['all']:
            def agg(s):return sum(z[f'd{t}r{l}'+s] for l in range(3)) if j=='all' else z[f'd{t}r{j}'+s]
            add(f'd{t}_predR{j}',agg('e'),agg('f'))
            add(f'd{t}_blockR{j}',agg('d'),agg('f'))
    for i in range(5):add(f'gate_{i}',z['slot7'][:,:,i])
    assert np.abs(z['ce_truth']-base).mean()<.001
    rs=table.finish()
    dump(f'{case}_store_{tag}.csv',rs)
    print(case,tag,len(base),base.size,'null MAE',np.abs(z['ce_truth']-base).mean())
    for a in rs:
        if a['metric'] in ['loss_'+s for s in ('F4','K4F4','V0','K7','simple','joint','fixed','doc','block','shift','wrong','D16','delta16','gradient16','random16','truth')]+['global_fraction','Denergy_D16','recovered_D16','gap_D16','simple_vs_joint','doc_vs_block','d4_blockRall','d7_blockRall']:
            print(a['metric'],*(round(a[k],6) for k in ('est','lo','hi')))
if __name__=='__main__':
    for tag in sys.argv[2:]:store_report(sys.argv[1],tag)
