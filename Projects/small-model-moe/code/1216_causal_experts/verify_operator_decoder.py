"""Independent prefill vs incremental test on real learned operator checkpoints and standard MoE variants."""
import torch
from util import *
from transfer import create
from stream import Decoder
from sparse_dispatch import enable_sparse

@torch.inference_mode()
def compare(m,x):
    m.eval()
    prior,p,t=m.traces(x)
    full=m.distribution(p,x)
    cache=Decoder(m,len(x))
    calls=[]
    handle=m.lm_head.register_forward_pre_hook(lambda module,inputs:calls.append(tuple(inputs[0].shape)))
    prob=[];gate=[];atten=[];r=[];w=[]
    for j in range(x.shape[1]):
        y,g,s,public=cache.step(x[:,j])
        prob.append(y);gate.append(g);atten.append(torch.nn.functional.pad(s,(0,x.shape[1]-j-1)))
        r.append(cache.operator_gate.clone());w.append(cache.operator_weight.clone())
    handle.remove()
    assert calls==[(len(x),m.dim)]*x.shape[1]
    metrics={}
    for k,z,ref in [('prob',torch.stack(prob,1),full),('gate',torch.stack(gate,1),p[1]),
                    ('copy',torch.stack(atten,2),p[2]),('r',torch.stack(r,1),t['r']),
                    ('write',torch.stack(w,1),t['weight'])]:
        assert z.shape==ref.shape
        metrics[k]=float((z-ref).abs().max())
    ncache=cache.cache_bytes()
    cache.reset()
    torch.testing.assert_close(cache.step(x[:,0])[0],prob[0],rtol=0,atol=0)
    print(type(m).__name__,m.arm,'steps',len(calls),'cache per seq',ncache//len(x),metrics,flush=True)
    assert max(metrics.values())<1.e-4

def check():
    path=ROOT/'remote/r13b/results/train/s2741_risk_all_10_operator_gated_both_unit_4_128_gridpast1'
    ck=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    assert sha(path/'final.pt')==json.load(open(path/'metrics.json'))['checkpoint']['sha256']
    m=create(**ck['config']['arch']);m.load_state_dict(ck['model'])
    data=np.load(ROOT/'text/dev.npy')
    compare(m,torch.tensor(data[:3,:256].astype('int64')))
    torch.manual_seed(933)
    for i in ('raw','bal','aux'):
        model=create('aligned_fair_top_plain_'+i+'_'+m.arm,vocab=169,dim=64,rank=32,layers=4,heads=4,span=31).eval()
        x=torch.randint(0,90,(4,31))
        compare(model,x)
        enable_sparse(model)
        compare(model,x)
if __name__=='__main__':check()
