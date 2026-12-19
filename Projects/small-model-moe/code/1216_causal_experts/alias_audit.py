"""Evaluate transfer AFTER training. No document class, group, or word labels enter the predictor."""
from util import *
from real_results import verify,dump
from confirm import restore
from measure import datasets,evaluate
from operator_memory import OperatorMemory
import torch,sys

def panel(pack,truth,condition):
    data=pack[0].cpu().numpy()
    meta=pack[2].cpu().numpy()
    assert len(data)%32==0
    assert np.all(meta[::2,0]==meta[1::2,0])
    alias=np.array(truth['aliases'])
    gr=np.array(truth['groups'])
    assert (data[:,31].reshape(-1,16,2)==alias[None,:,None]).all()
    j=np.full(data.max()+1,-1);j[alias]=np.arange(16)
    g=np.full_like(j,-1);g[gr]=np.arange(4)[:,None]
    b=g[data[:,31]]
    assert np.all(b>=0)
    doc=np.arange(len(data));start=(doc//32)*32+doc%2
    heads=start[:,None]+2*j[gr[:,0]][None,:]
    assert np.all(data[heads,31]==gr[:,0])
    flags=[]
    for h in (0,2):
        flags.append(data[heads[:,h],34]!=data[heads[:,h+1],34])
    special=flags[0] if condition=='nested' else np.zeros(len(doc),bool)
    if condition=='nested':
        assert np.array_equal(*flags) and special.sum()==(meta[:,0]!=0).sum()//4
    ret=dict(own=heads[doc,b],opposite=heads[doc,b^2],sibling=heads[doc,b^1])
    # A donor from a different parent has different answers on both anomaly variants.
    if condition!='single':
        assert np.array_equal(data[ret['opposite'],34]!=data[:,34],meta[:,0]>0)
    assert np.array_equal(data[ret['own'],34],data[:,34])
    assert np.array_equal(np.sort(data[::2,:34]),np.sort(data[1::2,:34]))
    for pos in (6,9,12,15,18,21,24,27,30,32,33):
        assert (data[heads,pos]==data[:,pos,None]).all()
    return dict(mask=meta[:,0],special=special,answer=data[:,34],group=b,heads=heads,**ret)

def rate(p,y,mask):
    assert p.shape==y.shape==mask.shape and np.array_equal(mask[::2],mask[1::2])
    if not mask.any():return None
    return float((p[mask]==y[mask]).reshape(-1,2).all(1).mean())

def basic(z,p,condition):
    y=p['answer'];v=z['pred'];task=p['mask']
    assert np.array_equal(z['answer'],y) and np.array_equal(z['task'],task)
    rare=task==2;flip=p['special']
    out=dict(regular=rate(v,y,task==0),head=rate(v,y,task==1),tail=rate(v,y,rare),
             tail_nll=float(z['ans_loss'][rare].mean()),tail_pairs=int(rare.sum()//2),
             specific=rate(v,y,rare&flip),shared=rate(v,y,rare&~flip),
             specific_pairs=int((rare&flip).sum()//2),tail_hits=int((v[rare]==y[rare]).reshape(-1,2).all(1).sum()))
    null=[]
    for k in range(4):
        mask=rare&(p['group']==k)
        allowed=np.unique(y[mask])
        assert len(allowed) in (8,16)
        u=v[mask].reshape(-1,2)
        null.append((np.isin(u,allowed).all(1)&(u[:,0]!=u[:,1])).mean()/(len(allowed)*(len(allowed)-1)))
        out['tail_g'+str(k)]=rate(v,y,mask)
    out['null_pair']=float(np.mean(null))
    return out

@torch.no_grad()
def counterfactual(m,pack,p,z,batch=64):
    assert isinstance(m,OperatorMemory) and not m.training and batch%32==0
    t=33
    chunks={}
    def record(k,v):chunks.setdefault(k,[]).append(v.detach())
    plan={k:torch.as_tensor(p[k],device='cuda') for k in ('own','opposite','sibling')}
    for j,x in enumerate(pack[0].split(batch)):
        x=x[:,:-1];n=len(x)
        assert n%32==0
        a=j*batch
        loc=torch.full((n,),t,dtype=torch.long,device=x.device)
        def predict(parts):return m.distribution(parts,x,loc)[:,0].argmax(1)
        records=[]
        h=m.lm_head.register_forward_hook(lambda layer,args,o:records.append(o.float()))
        try:
            with torch.autocast("cuda",torch.bfloat16):
                base,pred,diag=m.traces(x)
        finally:h.remove()
        assert len(records)==1
        record('raw',predict(pred))
        r=diag['r'][:,t]
        c=r[:,1:].sum(1,keepdim=True)
        q=r[:,1:]/c.clamp_min(1.e-30)
        record('q',q);record('mass',c[:,0])
        def use(value):
            route=diag['r'].clone();route[:,t]=value
            with torch.autocast("cuda",torch.bfloat16):
                v=m.revise(records[0],diag['u'],route)
                lp=v.log_softmax(-1)
            return predict((lp,*base[1:]))
        record('replay',use(r))
        for k,ids in plan.items():
            sel=ids[a:a+n]-a
            # Only move the conditional proportions, never the gate's total mass.
            record(k,use(torch.cat([r[:,:1],c*q[sel]],dim=1)))
        record('flat',use(torch.cat([r[:,:1],c.expand_as(q)/q.size(-1)],dim=1)))
    f={k:torch.cat(v).cpu().numpy() for k,v in chunks.items()}
    assert np.isfinite(f['q']).all() and np.all(f['mass']>0)
    assert np.array_equal(f['replay'],f['raw']) and np.array_equal(f['raw'],z['pred'])
    q=f['q'].astype('float64')
    heads=p['heads']
    dx=np.square(q[:,None]-q[heads]).sum(-1)
    win=dx==dx.min(1,keepdims=True)
    proba=win/win.sum(1,keepdims=True)
    i=np.arange(len(q));g=p['group'];rare=p['mask']==2;s=rare&p['special']
    y=p['answer']
    out=dict(assignment=float(proba[i,g][rare].mean()),
             parent_assignment=float((proba[i,g]+proba[i,g^1])[rare].mean()),
             same_answer=rate(f['own'],y,rare),move=rate(f['opposite'],y[p['opposite']],rare),
             change_orig=rate(f['opposite'],y,rare),swap_child=rate(f['sibling'],y[p['sibling']],s),
             no_child=rate(f['sibling'],y[p['sibling']],rare&~s),flat=rate(f['flat'],y,rare),
             c=float(f['mass'][rare].mean()),distance_same=float(dx[i,g][rare].mean()),
             distance_opposite=float(dx[i,g^2][rare].mean()),distance_sibling=float(dx[i,g^1][rare].mean()))
    return f,out

def audit(stage,split,diagnose=True):
    assert split in ('dev','eval')
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    train=ROOT/stage;verify(train)
    dest=ROOT/(stage+'_'+split+'_alias')
    first=next(train.glob('s*/config.json'))
    source=ROOT/json.load(open(first))['data']
    meta=verify(source)
    assert meta['kind']=='alias' and not meta['small']
    truth=json.load(open(source/'truth.json'))
    pack=datasets(source.name,split,'cuda')
    plan=panel(pack,truth,meta['condition'])
    link=dict(training=sha(train/'manifest.json'),data=sha(source/'manifest.json'),script=sha(HERE/'alias_audit.py'),
              stage=stage,split=split,condition=meta['condition'],world=meta['world'],diagnose=diagnose)
    if not dest.exists():
        dest.mkdir()
        save(dest/'start.json',link);shutil.copy(HERE/'alias_audit.py',dest)
    assert json.load(open(dest/'start.json'))==link
    if (dest/'manifest.json').is_file():
        verify(dest);return
    rows=[];shared={}
    for ck in sorted(train.glob('s*/final.pt')):
        name=ck.parent.name
        c=json.load(open(ck.parent/'config.json'));s=json.load(open(ck.parent/'metrics.json'))
        assert c['dataset_sha256']==link['data'] and c['data']==source.name and c['seed']==2000+meta['world']
        assert s['budget']==s['checkpoint']['tokens']==s['tensorboard']['last_token']==65536*35*c['epochs']
        assert s['updates']==1024*c['epochs'] and c['batch']==64
        assert sha(ck)==s['checkpoint']['sha256']
        for k in ('stream_sha256','trunk_sha256','updates','budget'):
            assert shared.setdefault(k,s[k])==s[k]
        path=dest/(name+'.json')
        if not path.exists():
            m=restore(ck.parent).requires_grad_(False)
            out=dest/(name+'_pred.npz')
            h=evaluate(m,pack,c['batch'],output=out)
            m.eval()
            z=dict(np.load(out))
            if split=='dev':
                assert s['dev']['macro_pair']==h['macro_pair']
                assert np.array_equal(np.load(ck.parent/'dev.npz')['pred'],z['pred'])
            a=basic(z,plan,meta['condition'])
            assert h['forward']['pair']==a['head'] and h['reverse']['pair']==a['tail']
            it=dict(arm=s['model']['arm'],seed=s['seed'],params=s['params'],world=meta['world'],condition=meta['condition'],
                    nll=h['nll'],seconds=s['train_seconds'],**a)
            for pt in s['history']:it['dev_tail_'+str(pt['step'])]=pt['reverse']['pair']
            if 'fork' in s:it['opening']=s['fork']['first_possible_update']
            if diagnose and isinstance(m,OperatorMemory):
                f,more=counterfactual(m,pack,plan,z,c['batch'])
                np.savez(dest/(name+'_q.npz'),**f)
                it.update(more)
            del m
            save(path,it)
        row=json.load(open(path))
        rows.append(row)
        print(name,*[row.get(k) for k in ('regular','head','tail','specific','assignment','move')],flush=True)
    dump(dest/'scores.csv',rows)
    seal(dest,dict(link,shared=shared,models=len(rows)))
if __name__=='__main__':audit(sys.argv[1],sys.argv[2])

