from analysis16 import *
def run(p):
    case,tag=p.stem.split('_live_')
    with np.load(p) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(v).all() for v in z.values())
    n,m=z['target'].shape;t=Table(case,tag,n,n*m)
    t.add('native',z['ref']);t.add('mae',z['mae']);t.add('v0',z['lexErr'],z['lexRef'])
    rows=[]
    for k,x in z.items():
        if not k.startswith('nll_'):continue
        name=k[4:];d=x-z['ref'];flip=z['winner']!=z['top_'+name]
        old=z['winner']==z['target'];cur=z['top_'+name]==z['target']
        t.add('loss_'+name,d);t.add('flip_'+name,flip);t.add('acc_'+name,cur.astype(float)-old)
        t.add('mae_'+name,abs(d));t.add('kl_'+name,z['kl_'+name])
        for v in 'FK':t.add(v+'_'+name,z[v+'_'+name],z[v+'ref'])
        t.add('vs_'+name,x-z['nll_solve'])
        rows.append(dict(case=case,tag=tag,method=name,n=n,targets=n*m,flips=flip.sum(),original=old.sum(),fixed=(~old&cur).sum(),hurt=(old&~cur).sum(),
            gt001=(d.mean(1)>.001).sum(),gt01=(d.mean(1)>.01).sum(),gt1=(d.mean(1)>.1).sum(),q99_word=np.quantile(abs(d),.99),max_word=abs(d).max(),q99_doc=np.quantile(d.mean(1),.99),max_doc=d.mean(1).max()))
    rs=t.finish();dump(p.stem+'.csv',rs);dump(p.stem+'_tails.csv',rows)
    print(p.stem,' '.join(r['metric']+' %.6f [%.6f,%.6f]'%(r['est'],r['lo'],r['hi']) for r in rs if r['metric'] in ['loss_solve','loss_writer','loss_mean','loss_beta','loss_oldBoth']))
if __name__=='__main__':
    for p in sorted(out.glob('*_live_*.npz')):run(p)

