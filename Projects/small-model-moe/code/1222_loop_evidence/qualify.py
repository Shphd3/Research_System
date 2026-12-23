"""Behavior screen before interpreting any mechanism for the same stimuli."""
from replay import *
from tasks import modes,load
from analysis16 import Table,dump
def select(p,h,labels):
    logits=p.logits(h)[:,0]
    probs=logits.log_softmax(-1)
    return torch.cat([logits.gather(-1,labels),probs.gather(-1,labels),logits.argmax(-1)[:,None]],-1)
def summary(a,meta,binding):
    j=np.arange(len(a));y=meta['y'];t=meta['t'];cf=meta['cf'];q=meta['q'];yc=y if binding else t
    log=a[:,:4];lg=a[:,4:8]
    diff=log[j,yc]-log[j,yc^1]
    asked=np.ones(len(y),dtype=bool) if binding else q==0
    acc=diff>0
    mg=diff[asked]
    ans=acc[asked]
    alt=diff[j^1]*(1 if not binding else -1)
    # On binding, reference orientation is the same candidate (not the rival's correct answer).
    both=acc&acc[cf]
    ms={'m':mg,'acc':ans,'pair':both[asked],'I':(diff-alt)[asked],'nll':-lg[j,yc][asked],'prob':np.exp(lg[j,yc][asked]),
        'correct4':(log.argmax(-1)==yc)[asked],'vocab1':(a[:,8]==meta['labels'][j,yc])[asked],
        'margin_pos_flip':(diff+diff[cf]>0)[asked],'bothQ':(acc&acc[j^1])[asked]}
    if not binding:
        ms['incidental']=alt[asked]
        ms['animal']=((log[j,y]>log[j,y^1])[~asked])
        ms['two_tasks4']=(((log.argmax(-1)==y)&(log.argmax(-1)[j^1]==y[j^1]))[asked])
    return ms
def meta_for(tasks):
    return {k:np.array([t[k] for t in tasks]) for k in ['g','y','t','l','q','order','phrase','slot','labels','cf']}
def qualify(n,f,case,v,mode):
    tasks=load(mode,v);meta=meta_for(tasks)
    entries=[]
    for j in range(0,len(tasks),48):
        chunk=tasks[j:j+48]
        x=gpu([t['ids'] for t in chunk])
        lab=gpu([t['labels'] for t in chunk]);idx=gpu([[x.size(1)-1]]*len(x))
        p=Matrix(n,f,x,idx,j==0)
        hs={f'x{t}':p.post[t+1][:,0] for t in range(10)}
        hs['answer']=select(p,p.h9,lab)
        hs['head7']=select(p,p.z,lab)
        hs['head8']=select(p,p.h8,lab)
        entries.append(npdict(hs))
    a=merge(out/f'{case}_native_{mode}_{v}.npz',entries)
    m=summary(a['answer'].astype(float),meta,mode.startswith('bind'))
    r=Table(case,mode+'_'+str(v),24,len(m['m']))
    for k,x in m.items():r.add(k,x)
    rows=r.finish()
    t={e['metric']:e for e in rows}
    ok={k:t[k]['lo']>cut for k,cut in dict(m=0,acc=.5,pair=.25,I=0).items()}
    name='strong' if all(ok[k] for k in ('m','acc','pair')) else ('direction' if ok['m'] and ok['acc'] else 'blocked')
    print(case,mode,v,name,'selective',ok['I'],' '.join('%s %.3f[%.3f,%.3f]'%(k,t[k]['est'],t[k]['lo'],t[k]['hi']) for k in ('m','acc','pair','I')),flush=True)
    return rows,dict(case=case,mode=mode,v=v,level=name,selective=ok['I'],groups=24,answers=len(m['m']),correct=int(m['acc'].sum()),pairs=len(m['pair'])//2,both=int(m['pair'].sum()//2))
if __name__=='__main__':
    with torch.no_grad():
        for case in sys.argv[1:]:
            n,f=boot(case);rs=[];names=[]
            for v in [0,1]:
                for mode in modes:
                    rec,meta=qualify(n,f,case,v,mode)
                    rs.extend(rec);names.append(meta)
            dump(case+'_qual.csv',rs);dump(case+'_gate.csv',names)
            del n,f;torch.cuda.empty_cache()
