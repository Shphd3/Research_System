"""Frozen E13 readout. Force prefill MoE outputs to be identical across all conditions."""
import os, time, numpy as np, torch
from pathlib import Path
from v6score import load_net
from grain import compress, READERS

torch.use_deterministic_algorithms(True)
Z=Path(os.environ['Z'])
out=Path(os.environ['GG'])
def load(arm):
    model=load_net(Path(os.environ['C'])/('run_'+arm)/'weights_015259.pt')
    assert model.checkpoint_step==15259 and model.arm==('v6' if arm=='full' else 'latest')
    return model

class Prefill:
    """Copy only past rows of the original MoE outputs; batch-dependent GEMMs may round differently."""
    def __init__(self,net,end):
        self.end=end
        self.saved={}
        self.handle=net.ffn.register_forward_hook(self.hook)
    def hook(self,module,args,y):
        layer=args[1]
        if layer not in self.saved:
            self.saved[layer]=y[:,:self.end].clone()
        else:
            y[:,:self.end]=self.saved[layer]
    def close(self):
        self.handle.remove()

def conditions():
    yield 'native',None
    for w in READERS:
        for side in ('K','V','KV'):
            for n in ((128,) if side=='KV' else (128,64)):
                yield f'{side}{w}_{n}',(w,side,n,False)
    yield 'swap',(6,'V',0,True)
    yield 'swapV6',(6,'V',128,True)

@torch.inference_mode()
def run(arm):
    start=time.time()
    net=load(arm)
    rows=np.load(Z/'data/test_384.npy')[-384:,:161]
    assert rows.shape==(384,161)
    methods=dict(conditions())
    loss=np.empty((len(methods),len(rows),32),np.float32)
    # only materialize the 32 required vocabulary distributions
    net.head.register_forward_pre_hook(lambda module,args:(args[0][:,128:],))
    for pos in range(0,384,16):
        ids=torch.as_tensor(rows[pos:pos+16].astype('int64'),device='cuda')
        tokens=ids[:,:-1];labels=ids[:,129:]
        past=Prefill(net,128)
        for i,(key,spec) in enumerate(methods.items()):
            y=net(tokens) if spec is None else compress(net,tokens,128,*spec)
            loss[i,pos:pos+16]=torch.nn.functional.cross_entropy(y.flatten(0,1),labels.flatten(),reduction='none').reshape(16,32).cpu().numpy()
            del y
        past.close()
        assert np.isfinite(loss[:,pos:pos+16]).all()
        print(arm,pos+16,round(time.time()-start,2),flush=True)
    np.savez(out/(arm+'_real.npz'),nll=loss,names=list(methods),rows=rows)

if __name__=='__main__':
    for arm in ('full','latest'):run(arm)
