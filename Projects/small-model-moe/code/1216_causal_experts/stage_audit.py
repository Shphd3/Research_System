"""Paired verification of an unchanged or jointly trained parent and a residual conditional branch.

Only replace the child's code. The parent prediction, prefix state, strength
and vocabulary projection stay with the recipient. A batch holds full panels.
"""
from alias_audit import panel,rate,basic,restore,datasets,evaluate
from util import ROOT,HERE,sha,seal,save,np,json,shutil
from real_results import dump,verify
import torch
import sys


def delta(m,u,code):
    bank=m.extension
    if bank.kind=='factor':
        return ((u.float()@bank.up.float())*code)@bank.down.float()
    d=u.shape[-1]
    weight=bank.bank.float().permute(1,0,2).reshape(d,-1)
    return ((u.float()@weight).reshape(*u.shape[:2],-1,d)*code[...,None]).sum(dim=-2)


@torch.no_grad()
def perturb(m,pack,panel_spec,saved):
    assert not m.training and m.extension is not None
    keys=['own','opposite','sibling']
    f={}
    def put(k,v):
        f.setdefault(k,[]).append(v.clone().cpu().numpy())
    for j,block in enumerate(pack[0].split(64)):
        x=block[:,:-1]
        n=len(x)
        assert n%32==0
        loc=torch.full((n,),33,dtype=torch.long,device=x.device)
        def preds(lp):
            return m.distribution((lp,*common[1:]),x,loc)[:,0].argmax(1)
        with torch.autocast('cuda',torch.bfloat16):
            common,pred,z=m.traces(x)
        put('raw',preds(pred[0]))
        put('absent',preds(z['before']))
        code=z['code']
        strength=z['r'][...,1:].sum(-1,keepdim=True)
        for key in ['replay',*keys]:
            moved=code
            if key!='replay':
                a=j*64
                ids=torch.tensor(panel_spec[key][a:a+n]-a,device=x.device)
                assert 0<=ids.min() and ids.max()<n
                moved=code.clone()
                moved[:,33]=code[ids,33]
            # The module multiplies both latent matrices in float32, then projects under autocast.
            with torch.autocast('cuda',enabled=False):
                child=delta(m,z['u'],moved)
                if key=='replay':assert torch.equal(child,z['change'])
                raw=m.residual_scale*2*strength*child
            with torch.autocast('cuda',torch.bfloat16):
                diff=(raw.to(m.salient_u.dtype)@m.salient_u.T).float()
                lp=(z['before'].float()+diff).log_softmax(-1)
            if key=='replay':assert torch.equal(lp,pred[0])
            put(key,preds(lp))
        put('code',code[:,33])
    f={k:np.concatenate(v) for k,v in f.items()}
    assert np.array_equal(f['raw'],f['replay']) and np.array_equal(f['raw'],saved['pred'])
    assert np.isfinite(f['code']).all()
    return f


def changes(f,p):
    y=p['answer']
    task=p['mask'];rare=task==2
    special=rare&p['special'];shared=rare&~p['special']
    r={}
    for key in ['raw','absent','own','opposite','sibling']:
        for label,sub in [('regular',task==0),('shared',shared),('specific',special)]:
            r[key+'_'+label]=rate(f[key],y,sub)
    for key in ['sibling','opposite']:
        r[key+'_moved']=rate(f[key],y[p[key]],special)
    for key in ['specific','shared']:
        r[key+'_gain']=r['raw_'+key]-r['absent_'+key]
    r['active']=float(np.count_nonzero(f['code'][rare],axis=1).mean())
    return r


def read_parent(c,m,d,p):
    prev=ROOT/c['parent_release']
    assert c['parent_digest']==sha(prev/'manifest.json')
    verify(prev)
    parent_file=prev/'final.pt'
    assert c['parent_file']==sha(parent_file)
    states=torch.load(parent_file,weights_only=False,map_location='cpu')['model']
    if m.phase=='locked':
        for name,param in states.items():
            assert torch.equal(param,m.state_dict()[name].cpu()),name
        assert np.array_equal(p['absent'],np.load(prev/'dev.npz')['pred'])
    assert d['prefix']['phase']==m.phase and d['prefix']['tokens']==65536*35
    assert d['prefix']['cumulative_budget']==4587520
    return d['prefix']['seconds']


def recheck(stage,w):
    src=ROOT/f'corpus_alias_nested{w}'
    train=ROOT/f'{stage}_nested{w}'
    dest=ROOT/(train.name+'_dev_child')
    verify(src);verify(train)
    spec=HERE/'recipes'/(stage+'.json')
    assert sha(spec)==sha(train/spec.name)
    keys=sum(json.load(open(spec))['queues'],[])
    pack=datasets(src.name,'dev','cuda')
    plan=panel(pack,json.load(open(src/'truth.json')),'nested')
    lineage=dict(training=sha(train/'manifest.json'),dataset=sha(src/'manifest.json'),code=sha(__file__),
                 condition='nested',split='dev',world=w,stage=stage,recipe=sha(spec))
    if not dest.exists():
        dest.mkdir();save(dest/'start.json',lineage)
        shutil.copy(__file__,dest)
    assert json.load(open(dest/'start.json'))==lineage
    if (dest/'manifest.json').exists():
        verify(dest);return
    rows=[]
    for i,arm in enumerate(keys):
        path=train/f's{2000+w}_{arm}'
        c=json.load(open(path/'config.json'))
        info=json.load(open(path/'metrics.json'))
        assert c['arch']['arm']==arm and c['seed']==2000+w
        assert c['dataset_sha256']==lineage['dataset']
        assert info['budget']==c['epochs']*2293760 and info['updates']==1024*c['epochs']
        assert c['epochs']+c.get('skip_epochs',0)==2
        job=dest/f'{i}.json'
        if not job.exists():
            import hashlib
            train_x=np.load(src/'train.npy',mmap_mode='r')
            rng=np.random.default_rng(c['data_seed'])
            a,b=[train_x[rng.permutation(len(train_x))] for _ in range(2)]
            dig=lambda t:hashlib.sha256(t.tobytes()).hexdigest()
            stream=dig(np.concatenate([a,b]))
            if 'prefix' in info:
                assert dig(a)==info['prefix']['stream'] and dig(b)==info['stream_sha256']
                initial=info['prefix']['initial']
            else:
                assert stream==info['stream_sha256']
                initial=info['trunk_sha256']
            ref=sum(json.load(open(HERE/'recipes/s42.json'))['queues'],[])[4]
            other=json.load(open(ROOT/f's42_nested{w}'/f's{2000+w}_{ref}'/'metrics.json'))
            assert other['trunk_sha256']==initial and other['stream_sha256']==stream
            m=restore(path).requires_grad_(False)
            pred=dest/f'{i}_pred.npz'
            h=evaluate(m,pack,c['batch'],output=pred)
            z=dict(np.load(pred));m.eval()
            assert info['dev']['macro_pair']==h['macro_pair']
            assert np.array_equal(z['pred'],np.load(path/'dev.npz')['pred'])
            s=basic(z,plan,'nested')
            s.update(head_specific=rate(z['pred'],z['answer'],(plan['mask']==1)&plan['special']),
                     head_shared=rate(z['pred'],z['answer'],(plan['mask']==1)&~plan['special']))
            s['pass_primary']=int(s['regular']>=.99 and s['head']>=.95 and s['tail']>=.90 and
                                  s['head_specific']>=.9 and s['specific']>=.80)
            f={}
            if m.extension is not None:
                f=perturb(m,pack,plan,z)
                np.savez_compressed(dest/f'{i}_switch.npz',**f)
                s.update(changes(f,plan))
                assert s['raw_specific']==s['specific'] and s['raw_shared']==s['shared']
            first=read_parent(c,m,info,f) if 'prefix' in info else 0.
            s.update(world=w,id=i,arm=arm,seed=c['seed'],phase=m.phase,
                     params=info['params'],trainable=info.get('prefix',{}).get('trainable',info['params']),
                     checkpoint=info['checkpoint']['sha256'],initial=initial,stream=stream,
                     train_seconds=info['train_seconds']+first,nll=h['nll'])
            save(job,s)
        s=json.load(open(job))
        rows.append(s)
        print(stage,w,i,s['head_specific'],s['specific'],s.get('sibling_moved'),flush=True)
    dump(dest/'scores.csv',rows);seal(dest,dict(lineage,models=len(rows)))


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    for task in sys.argv[1:]:
        tag,w=task.split('.')
        recheck(tag,int(w))

