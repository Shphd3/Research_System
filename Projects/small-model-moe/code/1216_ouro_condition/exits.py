"""Match r2 edits, read every later native exit. No early-exit training or adaptive gate."""
from instrument import torch,baseline
from replay import load_model
from tables import ROOT,prompts,np,json,Path
from inputs import WEIGHT_SHA,sha
from run import data
import time,sys

def capture_state(net,h):
    return net.lm_head(h[:,-1:].contiguous())[:,0]

def next_round(net,h,kw,t):
    for block in net.model.layers:
        h=block(h,current_ut=t,**kw)
    return net.model.norm(h)

def pack(z,code):
    assert torch.isfinite(z).all()
    maxval,best=z.max(1)
    return torch.cat([best[:,None],(z==maxval[:,None]).sum(1,keepdim=True),
                      z.gather(1,code).float()],1)

def official(net,x,at,replacement,exit_no):
    def inject(block,args,kwargs):
        if kwargs['current_ut']==at:
            return (replacement,)+args[1:],kwargs
    hook=net.model.layers[0].register_forward_pre_hook(inject,with_kwargs=True)
    try:
        return net(input_ids=x,use_cache=False,exit_at_step=exit_no-1,logits_to_keep=1).logits[:,0]
    finally:
        hook.remove()

@torch.inference_mode()
def main(tag):
    root=ROOT/'r2'; old=root/'main'
    meta=json.loads((old/'done.json').read_text())
    assert meta['taps']==[24,72,48]
    a=prompts(data('position'),0,0)
    with np.load(old/'input.npz') as saved:
        assert all(np.array_equal(saved[k],v) for k,v in a.items())
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    bank=root/'main_bank.npz'
    assert sha(bank)==json.loads((ROOT/'r4x/done.json').read_text())['meta']['main']
    rec={'model':WEIGHT_SHA,'bank':sha(bank),'exits.py':sha(Path(__file__)),
         'input':sha(old/'input.npz'),'cols':['top1','ties','code0','code1','code2','code3']}
    net=load_model()
    print(time.strftime('%T'),'verified weights')
    b={key:torch.as_tensor(v,device='cuda') for key,v in np.load(bank).items()}
    s,i=map(int,a['loc'][0])
    assert (a['loc']==[s,i]).all() and s<i
    for k in range(0,len(a['x']),16):
        x,code,cell=[torch.as_tensor(a[key][k:k+16],device='cuda') for key in ('x','code','cell')]
        base,c=baseline(net,x,meta['taps'])
        orig=np.load(old/f'b{k:03d}.npz'); res={}
        for stop in range(1,5):
            z=capture_state(net,c[stop*24]) if stop<4 else base
            if k==0:
                assert torch.equal(z,official(net,x,-1,None,stop))
            res[f'base{stop}']=pack(z,code)
        for j,tap in enumerate(meta['taps']):
            start=tap//24
            h=c[tap]
            for arm in ('shop','both'):
                state=h.clone()
                for slot,name,idx in [(s,'shop',0),(i,'item',1)][:1 if arm=='shop' else 2]:
                    direction=b[name][:,j,slot-s]
                    ids=cell[:,idx]
                    delta=direction[ids^1]-direction[ids]
                    state[:,slot]=(h[:,slot].float()+delta).to(h.dtype)
                assert ((state!=h).any(2).sum(1)==(1 if arm=='shop' else 2)).all()
                v=state
                for t in range(start,4):
                    v=next_round(net,v,c['common'],t)
                    z=capture_state(net,v)
                    if k==0:
                        assert torch.equal(z,official(net,x,start,state,t+1))
                    res[f'{arm}{start}_{t+1}']=pack(z,code)
                ai=meta['arms'].index(arm)
                saved=res[f'{arm}{start}_4'].cpu().numpy()
                assert np.array_equal(saved[:,0],orig[f'{tap}_top'][:,ai])
                assert np.array_equal(saved[:,2:],orig[f'{tap}_logit'][:,ai])
        np.savez(out/f'b{k:03d}.npz',**{key:v.cpu().numpy() for key,v in res.items()})
        print(k+16,time.strftime('%T'))
    (out/'done.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':main(sys.argv[1])
