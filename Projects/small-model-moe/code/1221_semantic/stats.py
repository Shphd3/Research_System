from pathlib import Path
import numpy as np,sys,json,csv,time
O,L=map(Path,sys.argv[1:3])
panel=json.loads((O/'panel.json').read_text())
def norm(h):
    return h/np.linalg.norm(h,axis=-1,keepdims=True)
def ridge(x,train,test,y):
    a=x[train];m=a.mean(0);a=a-m
    b=y[train];mu=b.mean(0);b=b-mu
    lam=(a*a).sum()/len(a)
    if len(a)<x.shape[1]:
        w=a.T@np.linalg.solve(a@a.T+np.eye(len(a))*lam,b)
    else:
        w=np.linalg.solve(a.T@a+np.eye(x.shape[1])*lam,a.T@b)
    return (x[test]-m)@w+mu
def boot(x,g):
    gs=np.unique(g)
    val=np.array([x[g==i].mean(axis=0) for i in gs])
    rng=np.random.default_rng(1847)
    ids=rng.integers(len(gs),size=(5000,len(gs)))
    w=np.stack([np.bincount(i,minlength=len(gs)) for i in ids])/len(gs)
    lo,hi=np.quantile(w@val,[.025,.975],axis=0)
    return np.stack([val.mean(axis=0),lo,hi],axis=-1)
def measure(case,task):
    data=np.load(O/f'{case}_{task}.npz')
    rows=[r for r in panel if r['task']==task]
    h=norm(data['h'].astype(float));n=len(h)
    g,y,t=[np.array([r[k] for r in rows]) for k in ['g','y','t']]
    group=g%24 if task=='bind' else g
    i=np.arange(n); signals={}; measures={}; saved={}
    if task=='topic':
        fine=np.array([r['fine'] for r in rows])
        Y=np.c_[np.eye(4)[y],np.eye(8)[fine]]
    elif task=='bind':
        Y=np.eye(12)[y]
    else:
        Y=np.eye(7)[y]
    if task!='math':
        for var in (['hold','seen'] if task=='topic' else ['hold']):
            pred=np.zeros((n,10,Y.shape[1]))
            for style in range(4):
                for fold in range(4 if var=='hold' else 1):
                    take=(group%4==fold) if var=='hold' else np.ones(n,bool)
                    train=(t!=style)&(~take if var=='hold' else True)
                    test=(t==style)&take
                    assert not (train&test).any()
                    for j in range(10):
                        pred[test,j]=ridge(h[:,j],train,test,Y)
            saved[var]=pred
            if task=='topic':
                signals[var+'4']=(pred[:,:,:4].argmax(2)==y[:,None])*1.
                signals[var+'8']=(pred[:,:,4:].argmax(2)==fine[:,None])*1.
                signals[var+'2']=(pred[i,:,4+fine]>pred[i,:,4+(fine^1)])*1.
            else:
                alt=y[i^4]
                signals['hold2']=(pred[i,:,y]>pred[i,:,alt])*1.
        def dist(a,b):
            return 1-(a*b).sum(-1)
        other=i-t+(t+1)%4
        signals['same']=dist(h,h[other])
        signals['different']=dist(h,h[i^(8 if task=='topic' else 4)])
        signals['gap']=signals['different']-signals['same']
        if task=='topic':
            signals['within']=dist(h,h[i^4])
        for mode in (['coarse','fine'] if task=='topic' else ['binding']):
            if mode=='coarse':
                win=y;alt=y^1;don='far';k=4
            elif mode=='fine':
                win=fine+4;alt=win^1;don='fine';k=2
            else:
                win=np.array([r['win'] for r in rows]);alt=win^1;don='far';k=2
            def gap(tag):
                a=data[tag]
                return a[i,win]-a[i,alt]
            def acc(tag):
                return (data[tag][:,:4].argmax(1)==y)*1. if k==4 else (gap(tag)>0)*1.
            a=acc('A')
            m={'native':a,'margin':gap('A')}
            if task=='bind':m['both']=a*a[i^4]
            for tag in 'BDE':
                m['cost_'+tag]=gap('A')-gap(tag)
                m['accgain_'+tag]=a-acc(tag)
                if task=='bind':m['bothgain_'+tag]=m['both']-acc(tag)*acc(tag)[i^4]
            for tag in ['p7','p8','d','rnd']:
                m[tag+'_shift']=gap(tag+'_same')-gap(tag+'_'+don)
                m[tag+'_samecost']=gap('A')-gap(tag+'_same')
            m['d_specific']=m['d_shift']-m['rnd_shift']
            if mode=='coarse':m['d_new']=gap('d_new')-gap('d_farnew')
            for key,val in m.items():measures[mode+'.'+key]=val
    else:
        # Different question IDs across train and test, fit only on problem statements.
        fold=np.random.default_rng(812).permutation(500)%5
        pred=np.zeros((n,10,7))
        for f in range(5):
            train=(t==0)&(fold[g]!=f)
            test=fold[g]==f
            for j in range(10):
                pred[test,j]=ridge(h[:,j],train,test,Y)
        saved['hold']=pred
        for typ,mask in [('problem',t==0),('solution',t==1)]:
            signals[typ]=(pred[mask].argmax(2)==y[mask,None])*1.
        group=g[t==0]
    for label,z in signals.items():
        for j in range(10):measures[label+f'.L{j}']=z[:,j]
        measures[label+'.8-7']=z[:,8]-z[:,7]
    stats=boot(np.stack(list(measures.values()),axis=-1),group)
    np.savez(O/f'scores_{case}_{task}.npz',**saved,**measures,group=group)
    return [[case,task,name,*v] for name,v in zip(measures,stats)]
if __name__=='__main__':
    for case in sys.argv[3:]:
        start=time.time()
        for task in ['topic','bind','math']:
            dest=O/f'{case}_{task}.npz'
            while not dest.exists():
                time.sleep(2)
            time.sleep(.1)
            rows=measure(case,task)
            with open(O/f'{case}_{task}.csv','w') as f:csv.writer(f).writerows(rows)
            print(case,task,round(time.time()-start,2))
