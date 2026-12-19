"""Replay a controlled communication path from the store token with time-specific K/V."""
from instrument import torch,baseline,replay
from run import data
from tables import ROOT,prompts,Path,json,np
from inputs import sha,WEIGHT_SHA
from replay import load_model,projection
from contextlib import contextmanager
import sys,time
# A channel number is the loop in which edited activations can leave the store token.
MODES={'old':('',''),'all':('234','234'),'second':('2','2'),'third':('3','3'),
       'fourth':('4','4'),'onlyK':('234',''),'onlyV':('','234')}
@contextmanager
def channels(net,pos,output=None,source=None,mode=None):
    calls={};hooks=[]
    def add(j,block):
        def hook(module,args,y):
            key=(j,block)
            loop=calls.get(key,1)+1
            calls[key]=loop
            if output is not None:
                output[loop,j,block]=y[:,pos].clone()
            else:
                arm=int(str(loop) in MODES[mode][block=='V'])
                z=y.clone()
                z[:,pos]=source[arm][loop,j,block]
                return z
        return hook
    for j in range(24):
        for b in 'KV':hooks.append(projection(net,j,b).register_forward_hook(add(j,b)))
    try:yield
    finally:
        for hook in hooks:hook.remove()
    assert len(calls)==48 and set(calls.values())=={4}

@torch.inference_mode()
def main(tag):
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    bank=ROOT/'r2/main_bank.npz'
    meta={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    meta.update(model=WEIGHT_SHA,bank=sha(bank),tables=sha(ROOT/'when.json'))
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    a=prompts(data('when'),0,0)
    np.savez(out/'input.npz',**a)
    s=int(a['loc'][0,0])
    shift=torch.tensor(np.load(bank)['shop'][:,0,0],device='cuda')
    assert s==a['loc'].min()
    net=load_model()
    for k in range(0,128,16):
        x,pos,code,cell=[torch.tensor(a[key][k:k+16],device='cuda') for key in ['x','pos','code','cell']]
        base,states=baseline(net,x,[24])
        h=states[24]
        edited=h.clone()
        shops=cell[:,0]
        edited[:,s]=(h[:,s].float()+(shift[shops^1]-shift[shops])).bfloat16()
        assert ((h!=edited).any(2).sum(1)==1).all()
        streams=[{},{}]; targets=[];res={}
        for i,state in enumerate((h,edited)):
            with channels(net,s,output=streams[i]):
                logits,_=replay(net,24,state,states['common'],pos)
            targets.append(logits)
        assert torch.equal(base,targets[0])
        for name in MODES:
            with channels(net,s,source=streams,mode=name):
                z,_=replay(net,24,h,states['common'],pos)
            if name in ('old','all'):assert torch.equal(z,targets[int(name=='all')]),name
            assert torch.isfinite(z).all()
            tok=z.argmax(1)
            res[name]=tok.cpu().numpy()
            res[name+'_scores']=z.gather(1,code).float().cpu().numpy()
            res[name+'_ties']=((z==z.max(1,keepdim=True).values).sum(1)>1).cpu().numpy()
        np.savez(out/f'b{k:03d}.npz',**res)
        print(k+16,time.strftime('%T'))
    (out/'done.json').write_text(json.dumps(dict(arms=MODES,checks='exact',n=128)))
if __name__=='__main__':main(sys.argv[1])
