from pathlib import Path
import json,csv,sys,os
import numpy as np
from evidence import score,paired
ROOT=Path(os.environ['COND_DIR'])
def save(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as stream:
        f=csv.DictWriter(stream,fieldnames=list(rows[0]))
        f.writeheader();f.writerows(rows)
def collect(folder):
    cfg=json.loads((folder/'done.json').read_text())
    with np.load(folder/'input.npz') as a: inp={k:a[k] for k in a.files}
    n=len(inp['label'])
    assert n==cfg['rows']*4 and cfg['maxerr']==0
    store={t:{} for t in cfg['taps']}
    for k in range(0,n,16):
        with np.load(folder/f'b{k:03d}.npz') as ds:
            for t,v in store.items():
                w=ds[f'{t}_attention'].astype('float64')
                assert w.shape==(16,len(cfg['arms']),24,16,4)
                assert (w>=0).all() and (w.sum(-1)<=1.00001).all()
                m=w.mean((2,3))
                assert (m.max(2)>0).all()
                choices=ds[f'{t}_choice']
                top=ds[f'{t}_top']
                tied=ds[f'{t}_ties']>1
                tok=top[:,:,None]==inp['code'][k:k+16,None,:]
                assert np.array_equal(choices,np.where(tok.any(2),tok.argmax(2),-1))
                labels=inp['label'][k:k+16]
                for j,arm in enumerate(cfg['arms']):
                    tag=arm.rstrip('0123')
                    if tag not in v:v[tag]={}
                    expected={'shop':2,'item':1,'lastshop':2,'queryshop':2,'randshop':2,
                              'spanshop':2,'spanitem':1,'base':0}.get(tag,3)
                    results=score(w[:,j],choices[:,j],labels^expected)
                    # Verify score against a separate sort and an explicit token comparison.
                    idx=m[:,j].argsort(axis=1)
                    runner=np.take_along_axis(m[:,j],idx[:,-2:],axis=1)
                    picked=np.where(runner[:,1]>runner[:,0],idx[:,-1],-1)
                    assert np.array_equal(picked,results['picked'])
                    assert np.array_equal(top[:,j]==inp['code'][np.arange(k,k+16),labels^expected],results['answer'])
                    assert np.array_equal(results['joint'],results['answer'] & (picked==(labels^expected)))
                    metrics={name:results[name] for name in ('hit','answer','joint','margin','mass')}
                    metrics.update(diag=choices[:,j]==(labels^3),old=choices[:,j]==labels,
                                   shopanswer=choices[:,j]==(labels^2),tied=tied[:,j],
                                   strict=(~tied[:,j])&results['answer'],
                                   rowshop=picked==(labels^2),strictjoint=(~tied[:,j])&results['joint'])
                    for key,val in metrics.items():v[tag].setdefault(key,[]).append(val)
    for t,arms in store.items():
        for tag,values in arms.items():
            for m,x in values.items():
                reps=4 if tag.startswith('rand') else 1
                values[m]=np.array(x).reshape(n//16,reps,16).mean(1).ravel()
                assert len(values[m])==n
        base=arms['base']['answer']
        for bit in (1,2,3):arms['base']['pair'+str(bit)]=base*base[np.arange(n)^bit]
        for a in [k for k in ('shop','randshop','lastshop') if k in arms]:
            arms[a]['changed']=arms[a]['joint']*(1-arms['base']['rowshop'])*(1-arms['base']['shopanswer'])
    return inp,store

def combine(history,flip,rare):
    out={}
    for t,arms in history.items():
        res=out[t]={}
        for a,d in arms.items():
            res[a]={}
            for m,x in d.items():
                choose=np.isin(np.arange(len(x))%4,[0,3])
                res[a][m]=np.where(choose==rare,x,flip[t][a][m])
    return out

def summarize(path):
    panels={}
    meta={}
    for name in ['main','wording','history','flip','codes']:
        if not (path/name/'done.json').exists():continue
        meta[name],panels[name]=collect(path/name)
    if 'flip' in panels:
        A,B=meta['history'],meta['flip']
        assert all(np.array_equal(A[k],B[k]) for k in ('label','code','pos','table','cell','loc'))
        for q in ('rare','common'):
            panels[q]=combine(panels['history'],panels['flip'],q=='rare')
            meta[q]=A
    rows=[];comparisons=[];cases={}
    def compare(panel,t,key,x,y):
        res=paired(x,y,meta[panel]['table'])
        comparisons.append(dict(panel=panel,step=t,name=key,**res))
    for name,store in panels.items():
        for t,arms in store.items():
            for a,metrics in arms.items():
                for metric,v in metrics.items():
                    res=paired(v,np.zeros_like(v),meta[name]['table'])
                    rows.append(dict(panel=name,step=t,arm=a,metric=metric,n=len(v),**res))
                    cases[f'{name}_{t}_{a}_{metric}']=v
            for arm in ('shop','item','randboth','reverse','base','lastboth'):
                compare(name,t,'both_minus_'+arm,arms['both']['diag'],arms[arm]['diag'])
            if 'spanboth' in arms:
                for arm in ('spanshop','spanitem','randspan','spanreverse','end','both','rest','twocopy'):
                    compare(name,t,'spanboth_minus_'+arm,arms['spanboth']['diag'],arms[arm]['diag'])
                for arm in ('end','queryboth','twocopy','rest'):
                    compare(name,t,'both_minus_'+arm,arms['both']['diag'],arms[arm]['diag'])
            for metric in ['hit','answer','joint','changed','margin']:
                compare(name,t,'shop_minus_random_'+metric,arms['shop'][metric],arms['randshop'][metric])
            print(name,t,*[f'{a}={v.mean()*100:.1f}' for a,v in [
             ('base',arms['base']['answer']),('shop',arms['shop']['answer']),('item',arms['item']['answer']),
             ('both',arms['both']['answer']),('rand',arms['randboth']['answer']),('last',arms['lastboth']['answer']),
             ('attention',arms['shop']['hit']),('joint',arms['shop']['joint']),('randJ',arms['randshop']['joint'])]])
        for a,k in [('both','answer'),('shop','answer'),('shop','joint'),('shop','hit'),('lastboth','answer')]:
            compare(name,24,'first_minus_third_'+a+'_'+k,store[24][a][k],store[72][a][k])
        if name=='rare':
            for t in (24,72):
                for a,k in [('base','answer'),('both','answer'),('shop','answer'),('shop','joint'),('lastboth','answer')]:
                    compare(name,t,'one_minus_21_'+a+'_'+k,store[t][a][k],panels['common'][t][a][k])
    if 'codes' in panels:
        X,Y=meta['main'],meta['codes']
        n=len(Y['label'])
        assert np.all(X['code'][:n]!=Y['code']) and (X['x'][:n]!=Y['x']).sum(1).min()==4
        for t,arms in panels['codes'].items():
            for a in ('both','shop','item','spanboth','base','queryboth','end','randboth','spanshop'):
                z=arms[a]['answer']*panels['main'][t][a]['answer'][:n]
                res=paired(z,np.zeros_like(z),Y['table'])
                if a!='randboth':
                    rows.append(dict(panel='code_pair',step=t,arm=a,metric='double',n=n,**res))
    save(path/'rates.csv',rows)
    save(path/'paired.csv',comparisons)
    np.savez_compressed(path/'cases.npz',**cases)

if __name__=='__main__':summarize(ROOT/sys.argv[1])
