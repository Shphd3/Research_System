"""Recount exclusions, paired predictions and exposure from the archived example stream.
Training updates never use the quantities computed here. Analysis is read-only on runs.
"""
from universal import *
import csv,itertools,functools

def write(fn,rows):
    rows=list(rows)
    assert len(rows)>0
    with open(fn,'x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def averages(rows):
    return {k:np.mean([r[k] for r in rows]) for k in rows[0] if all(isinstance(r.get(k),(float,int,np.number)) for r in rows)}
def estimate(d,y_pred,y,loss,expected):
    assert y.shape==y_pred.shape==loss.shape and len(y)%16==0
    assert np.isfinite(loss).all() and (loss>=0).all()
    assert np.array_equal(y,expected),d
    idx=np.arange(len(y))
    assert (y[idx^4]==y).all() and (y[idx^1]!=y).all() and (y[idx^8]!=y).all()
    ok=y_pred==y
    b,i,s=[ok&ok[idx^j] for j in (8,1,4)]
    pair=np.stack([b[(idx&8)==0],i[(idx&1)==0]])
    row=dict(n=len(y),acc=ok.mean(),paired=pair.mean(),branch=b.mean(),item=i.mean(),alias=s.mean(),
             both=(i&b).mean(),nll=loss.astype(float).mean())
    return row,ok,pair

def recheck(d,summary,step,k,y,full):
    if not full and len(y)>1024:
        gids=np.arange(0,len(y)//16,max(1,len(y)//1024))
        y=y[(gids[:,None]*16+np.arange(16)).ravel()[:1024]]
    with np.load(d/f'{k}_{step}.npz',allow_pickle=False) as pred:
        vals,ok,pair=estimate(d,pred['pred'],pred['gold'],pred['nll'],y)
    for f,v in vals.items():
        assert abs(v-summary[f])<=max(3e-6,abs(v)*1e-6),(f,v,summary[f],d)
    return vals,ok,pair

@functools.lru_cache(maxsize=10)
def input_checks(rel,task,ep,dose,batch):
    root=ROOT/rel
    mr=read(root/'manifest.json')
    assert sha(root/'arrays.npz')==mr['files']['arrays.npz']
    with np.load(root/'arrays.npz',allow_pickle=False) as d:
        truth={k:d[k+'_y'] for k in ('tail','old','regular','curve') if k+'_y' in d}
        if task=='lookup':
            n=mr['warm']
            rng=np.random.default_rng([mr['seed'],348])
            ids=np.concatenate([np.arange(n)]+[rng.permutation(n) for _ in range(ep-1)])
            a,b=[np.concatenate([d[dose+'_'+s][ids],d['after_'+s]]) for s in ['x','y']]
            assert len(a)==len(b)
            stream=digest(a,b)
            post=digest(d['after_x'],d['after_y'])
            counts=np.r_[np.zeros(len(ids),int),d['rare_count']]
            start=len(ids)//batch
            end=(len(ids)+mr['joint'])//batch
        elif task=='e15':
            ids=np.concatenate([np.arange(65536)]+[np.random.default_rng([mr['seed'],637,j]).permutation(65536) for j in range(1,ep)])
            stream=digest(d['train_x'],d['train_y'],ids)
            post=mr['input_sha']
            counts=d['rare_count'][ids]
            start=1024;end=min(4096,len(ids)//batch)
        else:raise ValueError(task)
        return truth,stream,post,np.cumsum(counts.reshape(-1,batch).sum(1)),start,end,sha(root/'manifest.json')

def lost(src,mid,after):
    p=int(src.sum())
    m=int((src&~mid).sum())
    q=int((src&~after).sum())
    return dict(prev=p,lost_joint=m,lost_late=q,loss_frac=q/p if p else None,loss_joint=m/p if p else None,gained_late=int((after&~src).sum()))

def summarize(d):
    c=read(d/'config.json');st=read(d/'start.json')
    rep=read(d/'metrics.json');ev=read(d/'curve.json')
    assert st==rep['info'] and ev==rep['evals']
    truth,stream,post,counts,a,b,asset=input_checks(c['data'],c['task'],c['epochs'],c['dose'],c['batch'])
    assert st['stream']==stream and st['post']==post and asset==c['asset_hash']
    n=st['steps']
    assert n==len(counts) and n*c['batch']==st['budget'] and n==ev[-1]['step']
    snaps=read(d/'checkpoints.json')
    assert snaps['final.pt']['sha']==rep['sha'] and {f['step'] for f in snaps.values()}=={a,b,n}
    with np.load(d/'updates.npz') as u:
        assert np.all(u['count']==c['batch']) and np.array_equal(u['tail_count'],counts)
        assert np.isfinite(u['rows']).all() and np.isfinite(u['lr']).all()
        loads=u['rows'][:,4:]
        assert np.allclose(loads.sum(1),1) and (loads>=0).all()
        rate=u['lr'].copy()
        assert np.allclose(u['rows'][:,3],u['rows'][:,0]+c['lb']*u['rows'][:,1],rtol=1e-6,atol=1e-5)
    key=dict(world=c['world'],label=c['label'],dose=c['dose'])
    row=dict(**key,steps=n,params=st['params'],targets=st['budget'],inputs=st['budget']*c['arch']['span'],
             init=st['initial'],base=st['backbone'],seed=st['seed'],train_s=rep['seconds'],elapsed_s=rep['elapsed'],
             average_load_max=loads.mean(0).max(),rate=digest(rate),stream=stream,post=post,device=st['gpu'])
    seq=[];history={};items={}
    for tick in ev:
        t=tick['step']
        assert t*c['batch']==tick['tokens']
        if 'tail_seen' in tick:assert tick['tail_seen']==counts[t-1]
        for k in truth:
            if not isinstance(tick.get(k),dict):continue
            vals,ok,pair=recheck(d,tick[k],t,k,truth[k],t in (a,b,n) or k=='tail')
            seq.append(dict(**key,step=t,targets=t*c['batch'],panel=k,rare=counts[t-1],per_cell=counts[t-1]/32,**vals))
            history[k,t]=vals
            if t in (a,b,n):items[k,t]=ok,pair
    if c['task']=='lookup':
        def cols(title,vals):
            for k,v in vals.items():
                if k!='n':row[title+'_'+k]=v
        ts=range(a+(b-a)//8,b+1,(b-a)//8)
        assert all(counts[t-1]==128*j for j,t in enumerate(ts,start=1))
        for panel in truth:
            if panel=='curve':continue
            for label,t in [('start',a),('joint',b),('late',n)]:
                cols(label+'_'+panel,history[panel,t])
        cols('auc',averages([history['tail',t] for t in ts]))
        row['learned']=row['auc_paired']-row['start_tail_paired']
        row['learned_end']=row['joint_tail_paired']-row['start_tail_paired']
        for panel in ['old','regular','tail']:
            for i,k in enumerate(['acc','paired']):
                z=[items[panel,t][i] for t in (a,b,n)]
                cols(panel+'_'+k,lost(*z))
                cols(panel+'_'+k+'_new',lost(z[1],z[2],z[2]))
    else:
        for t in (1024,4096,n):
            for k in ('tail','old'):
                row[f'{k}_{t}']=history[k,t]['paired']
        for threshold in (.5,.9):
            reaches=[t for k,t in history if k=='tail' and history[k,t]['paired']>=threshold]
            row[f'first_{threshold}']=min(reaches) if reaches else None
    return row,seq

def comparison(rows):
    data={(r['world'],r['dose'],r['label']):r for r in rows}
    assert len(data)==len(rows)
    dif=[]
    for w in sorted({r['world'] for r in rows}):
        s=[r for r in rows if r['world']==w]
        for k in ['seed','post','targets']:assert len({r[k] for r in s})==1,(k,w)
        for dose in set(r['dose'] for r in s):
            assert len({r['stream'] for r in s if r['dose']==dose})==1
        labels={r['label'] for r in s}
        for i,j in itertools.permutations(sorted(labels),2):
            if any((w,h,k) not in data for h in ('H','L') for k in [i,j]):continue
            a,b,c,d=[data[w,h,k] for k in (i,j) for h in ('H','L')]
            assert a['init']==b['init'] and c['init']==d['init']
            z=dict(world=w,left=i,right=j,same_base=int(a['base']==c['base']),same_init=int(a['init']==c['init']),same_params=int(a['params']==c['params']),same_lr=int(a['rate']==c['rate']))
            for f in ('auc_paired','start_tail_paired','joint_tail_paired','late_tail_paired','auc_nll','auc_branch','auc_item','auc_acc','start_old_paired','joint_old_paired','late_old_paired','learned','learned_end','old_paired_loss_frac','tail_paired_new_loss_frac'):
                if any(p[f] is None for p in [a,b,c,d]):continue
                z[f+'_H']=a[f]-c[f];z[f+'_L']=b[f]-d[f]
                z[f+'_did']=z[f+'_H']-z[f+'_L']
            dif.append(z)
    return dif

def locate(tag):
    p=ROOT/tag
    if not (p/'train').is_dir():p=ROOT/'remote'/tag/'results'
    assert (p/'train').is_dir()
    return p

def stage(tag,partial=False):
    p=locate(tag)
    rows=[];seq=[]
    if not partial:assert (p/'DONE').exists()
    for path in sorted((p/'train').glob('*/metrics.json')):
        r,e=summarize(path.parent);rows.append(r);seq.extend(e)
    pairs=comparison(rows)
    if not partial:
        z=ROOT/'analysis'/tag
        z.mkdir(parents=True)
        write(z/'arms.csv',rows);write(z/'curves.csv',seq)
        if pairs:write(z/'paired.csv',pairs)
        shutil.copy(__file__,z)
        seal(z,dict(tag=tag,models=len(rows),source=str(p),label='recounted paired predictions on full panels'))
    return rows,pairs

if __name__=='__main__':
    for name in sys.argv[1:]:
        rows,pairs=stage(name.strip('+'),name.startswith('+'))
        for z in rows:
            print(z['world'],z['dose'],z['label'],*[f'{100*z[k]:.2f}' for k in ('start_tail_paired','auc_paired','joint_tail_paired','late_tail_paired','auc_branch','auc_item','start_old_paired','late_old_paired','tail_1024','tail_4096','tail_8192') if k in z])

