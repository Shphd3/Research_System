"""No additional model evaluations. Score per paired occupational contrast."""
import numpy as np,csv,json,os,hashlib
from pathlib import Path
out=Path(os.environ['H17_OUT']);log=Path(os.environ['H17_LOG']);old=Path(os.environ['EV_OUT'])
paths=sorted(out.glob('base-*.npz'))
rng=np.random.default_rng(122217)
picks=rng.integers(0,24,(10000,24))
def dump(name,rows):
    with (log/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def reduceheads(x):return x.reshape(len(x),-1).mean(1)
def score(path):
    case,tag=path.stem.split('_',1)
    meta=json.loads(((out if tag=='fresh_0' else old)/(tag+'.json')).read_text())
    with np.load(path) as f:z={k:v.astype(float) for k,v in f.items()}
    assert all(np.isfinite(v).all() for v in z.values())
    J=np.arange(0,len(meta),2);t=np.array([meta[j]['t'] for j in J])
    groups=np.array([meta[j]['g'] for j in J])
    assert np.all(groups==np.arange(len(J))//16)
    K=J^8
    assert all(meta[j]['labels']==meta[j^8]['labels'] and meta[j]['t']!=meta[j^8]['t'] for j in J)
    metric={}
    m={};nll={}
    for k in ('A','B','C','D','S','Cwrong','Dwrong','Cheat','Dheat','native','Bref','Aself','Bself'):
        h=z[k];m[k]=h[J,t]-h[J,t^1];nll[k]=-h[J,4+t]
        metric['m_'+k]=m[k];metric['nll_'+k]=nll[k]
        metric['acc_'+k]=m[k]>0
        metric['both_'+k]=(m[k]>0)&(m[k][np.arange(len(J))^4]>0)
    metric['specific']=m['A']-(z['A'][J^1,t]-z['A'][J^1,t^1])
    for k in ['A','B','C','D']:
        metric['top1_'+k]=(z[k][J,8]==np.array([meta[j]['labels'][meta[j]['t']] for j in J]))
    for label,k,r in [('total','A','B'),('repair','C','B'),('damage','A','D'),('repair_wrong','Cwrong','B'),('damage_wrong','A','Dwrong'),('repair_heat','Cheat','B'),('damage_heat','A','Dheat'),('repair_vs_wrong','C','Cwrong'),('damage_vs_wrong','Dwrong','D'),('repair_vs_heat','C','Cheat'),('damage_vs_heat','Dheat','D'),('syn','A','S')]:
        metric[label]=m[k]-m[r];metric['gain_nll_'+label]=nll[r]-nll[k]
        metric['net_acc_'+label]=(m[k]>0).astype(int)-(m[r]>0)
    for k in ('fa','fb','fs','massA','massB'):
        metric[k]=reduceheads(z[k][J])
    metric['share_shift']=metric['fa']-metric['fb']
    metric['mean_abs_shift']=reduceheads(abs(z['fa'][J]-z['fb'][J]))
    wa,wb,ws=(z[k][J] for k in ('wa','wb','ws'))
    ref=z['wa'][J^2]-z['wa'][J^3]
    direction=ref/np.maximum(np.linalg.norm(ref,axis=-1,keepdims=True),1e-30)
    for label,array in [('coarse',wb),('syn',ws)]:
        metric['tv_'+label]=.5*abs(wa-array).sum(2).mean(1)
        metric['align_'+label]=((wa-array)*direction).sum(2).mean(1)
    metric['aligned_vs_syn']=metric['align_coarse']-metric['align_syn']
    for label,ar in [('heat',z['wdheat'][J]),('wrong',z['wdwrong'][J])]:
        metric['tv_'+label]=.5*abs(wa-ar).sum(2).mean(1)
    for k,r in [('A','native'),('B','Bref'),('A','Aself'),('B','Bself')]:
        metric['abserr_'+r]=np.abs(m[k]-m[r])
    header=dict(case=case,material=tag)
    names=list(metric);Y=np.array([metric[k] for k in names]).T.astype(float)
    by=Y.reshape(24,16,-1).mean(1)
    weights=np.stack([(picks==g).mean(1) for g in range(24)],1)
    low,hi=np.percentile(weights@by,[2.5,97.5],axis=0)
    stats=[dict(**header,metric=k,groups=24,items=384,est=by[:,j].mean(),lo=low[j],hi=hi[j],positive=int((by[:,j]>0).sum())) for j,k in enumerate(names)]
    grouped=[dict(**header,group=i,**dict(zip(names,Yrow))) for i,Yrow in enumerate(by)]
    qc=dict(**header,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),conservation=z['conservation'].max(),heat_error=z['heat_error'].max(),fallback=int(z['fallback'][J].sum()))
    for k,r in [('A','native'),('B','Bref'),('A','Aself'),('B','Bself')]:
        qc['mae_'+r]=metric['abserr_'+r].mean()
        qc['max_'+r]=metric['abserr_'+r].max()
        qc['argmax_'+r]=int((z[k][J,8]!=z[r][J,8]).sum())
    counts=[]
    for label,r,k in [('total','B','A'),('repair','B','C'),('damage','D','A')]:
        counts.append(dict(**header,contrast=label,lower=r,upper=k,n=384,improved=int(((m[k]>0)&(m[r]<=0)).sum()),worsened=int(((m[k]<=0)&(m[r]>0)).sum()),margin_up=int((m[k]>m[r]).sum()),loss_better=int((nll[k]<nll[r]).sum())))
    if case=='base-15259' and tag=='action_0':
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(old.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
        j=254;row=meta[j];slot=106+row['order']*11
        e=dict(row=j,question=row['short'],other=meta[j^1]['short'],answer=row['words'][row['t']],rival=row['words'][row['t']^1],tokens=[tok.decode([w]) for w in row['ids'][slot+2:slot+10]],P=slot,N=223-slot,chosen_head=int(abs(z['fa'][j]-z['fb'][j]).argmax()))
        for name in ['fa','fb','wa','wb','massA','massB','s8']:e[name]=z[name][j].reshape(8,-1).tolist()
        e['cells']={k:dict(m=m[k][j//2],nll=nll[k][j//2],p=float(np.exp(-nll[k][j//2])),top=tok.decode([int(z[k][j,8])])) for k in ('A','B','C','D')}
        (log/'example.json').write_text(json.dumps(e,indent=2,ensure_ascii=False))
    return stats,grouped,qc,counts
if __name__=='__main__':
    assert len(paths)==7,len(paths)
    allres=[score(p) for p in paths]
    for i,name in enumerate(('effects.csv','by_pair.csv','quality.csv','counts.csv')):
        dump(name,[e for q in allres for e in ([q[i]] if i==2 else q[i])])
