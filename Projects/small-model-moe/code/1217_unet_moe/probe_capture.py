"""Freeze the LM. Measure six actual expert-pair interventions at the last layer."""
from universal import *
import torch
from torch.nn import functional as F
from engine import build, fingerprint
from pair_response import responses, choose_pair
from text_verify import masks

def load_model(a):
    root=ROOT/a['root']
    check_files(root,a['hashes'])
    c=read(root/'config.json')
    record=read(root/'metrics.json')
    assert c['label']==a['lm'] and c['world']==a['root_seed'] and c['arch']['balance']=='aux'
    assert c['arch']['depth']==3 and c['arch']['dim']==256 and c['arch']['last_phase']=='heads'
    assert c['asset_hash']==sha(ROOT/'inputs/dclm/manifest.json') and c['task_config']['split']=='eval'
    assert c['task_config']['rows']==65536 and c['batch']==32
    obj=torch.load(root/'final.pt',map_location='cpu',weights_only=False)
    assert obj['step']==2048 and obj['tokens']==16777216 and obj['config']==c and record['sha']==a['hashes']['final.pt']
    m=build(c['arch'])
    m.load_state_dict(obj['model'],strict=True)
    assert fingerprint(m)==record['final']
    return m.eval().requires_grad_(False).cuda()

@torch.no_grad()
def capture(m,rows,score=True,batch=32):
    device=m.layers[-1].router.weight.device
    assert not m.training
    state={}
    def layer_hook(key):
        def store(_module,_inputs,out):
            state[key]=out[0]
        return store
    def route(_module,inp,out):
        state['h']=inp[0];state['X']=out
    handles=[m.layers[j].register_forward_hook(layer_hook(name)) for j,name in enumerate(('F','G'))]
    last=m.layers[-1]
    handles.append(last.norm2.register_forward_hook(route))
    levels={k:[] for k in ['F','G','X']}
    words=torch.as_tensor(rows.astype(np.int64),device=device)
    out=[]
    try:
        for sub in words.split(batch):
            with torch.amp.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                result=m(sub[:,:-1].contiguous(),trace=score,last=not score)
                for key in levels:
                    x=state[key] if key=='X' else last.norm1(state[key])
                    levels[key].append(x.flatten(0,1).float())
                if score:
                    target=sub[:,1:].reshape(-1)
                    logits=result['logits'].flatten(0,1)
                    native=F.cross_entropy(logits.float(),target,reduction='none')
                    scores=result['scores'][:,:,-1].reshape(-1,4)
                    l,sel=responses(m,state['h'].flatten(0,1),state['X'].flatten(0,1),scores,target)
                    out.append((l,sel,native))
                    del logits, target, scores
                del result
                state.clear()
    finally:
        for h in handles:h.remove()
    arrays={k:torch.cat(v) for k,v in levels.items()}
    if not score:return arrays,None
    losses,native,orig=[torch.cat(t).cpu().numpy() for t in zip(*out)]
    assert np.isfinite(losses).all()
    return arrays,dict(losses=losses,native=native,token=rows[:,:-1].reshape(-1),
                       target=rows[:,1:].reshape(-1),original=orig)

def agreement(obs,reference=None):
    forced=obs['losses'][np.arange(len(obs['native'])),obs['native']]
    diffs={'forced':np.abs(forced-obs['original'])}
    if reference is not None:
        assert reference.size==len(forced)
        diffs['stored']=np.abs(obs['original']-reference.reshape(-1))
    stats={k:dict(mae=float(v.mean()),max=float(v.max()),q99=float(np.quantile(v,.99))) for k,v in diffs.items()}
    assert all(v['mae']<.001 for v in stats.values()),stats
    return stats

def data(n):
    p=ROOT/'inputs/dclm'
    def rows(name,k):return np.load(p/(name+'.npy'),mmap_mode='r')[:k].copy()
    ar={name:rows(name,k) for name,k in n.items()}
    assert all(x.shape==(n[key],257) for key,x in ar.items())
    ids=[set(map(bytes,x)) for x in ar.values()]
    # No example appears on both sides. Within-split repetition is retained.
    assert all(not a&b for i,a in enumerate(ids) for b in ids[i+1:])
    return ar,np.load(p/'groups.npy')

def observed(m,inputs,groups,model,d):
    states={};meta={};obs={}
    for name,rows in inputs.items():
        values,got=capture(m,rows,name!='train')
        states[name]=values
        if got is None:continue
        ref=None
        if name=='eval':
            with np.load(ROOT/model['root']/'tail_2048.npz') as z:ref=z['loss'][:len(rows)]
        meta[name]=agreement(got,ref)
        for bucket,arr in masks(rows,groups).items():got[bucket]=arr.reshape(-1)
        for k,v in got.items():obs[name+'_'+k]=v
    save(d/'agreement.json',meta)
    np.savez_compressed(d/'observed.npz',**obs)
    return states,obs

