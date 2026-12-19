"""Check a real checkpoint from storage against each prefix of batched held-out data."""
import sys, os
from pathlib import Path
from util import ROOT, sha, np, json
import torch, math
if 'CE_VERIFY_CODE' in os.environ:
    sys.path.insert(0, os.environ['CE_VERIFY_CODE'])
from study import Study
from stream import Decoder

@torch.no_grad()
def check(stage,seed,arm,rows=8):
    path=ROOT/f'remote/{stage}/results/train/s{seed}_{arm}'
    met=json.load(open(path/'metrics.json'))
    assert sha(path/'final.pt')==met['checkpoint']['sha256']
    c=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    assert c['config']['arch']['arm']==arm
    m=Study(**{**c['config']['arch'],'arm':arm.removeprefix('risk_all_10_')})
    m.load_state_dict(c['model'])
    m.cuda().eval()
    x=torch.tensor(np.load(ROOT/'text/dev.npy')[:rows,:-1],device='cuda',dtype=torch.int64)
    for edit in (True,False):
        lp,g,a=m.predict(x,disable=() if edit else ('study',))
        for bias in (0.,-1.):
            shifted=g.clone()
            shifted[:,:,1:]*=math.exp(bias)
            shifted/=shifted.sum(-1,keepdim=True)
            ref=m.distribution((lp,shifted,a),x)
            d=Decoder(m,rows,bias=bias,edit=edit)
            size=d.cache_bytes()
            seq=torch.stack([d.step(w.contiguous())[0] for w in x.T],dim=1)
            assert size==d.cache_bytes()
            print(stage,seed,arm,rows,x.shape[-1],edit,bias,size,(ref-seq).abs().max().item(),
                  int((ref.argmax(-1)!=seq.argmax(-1)).sum()),flush=True)
            torch.testing.assert_close(ref,seq,rtol=6e-5,atol=8e-6)
            d.reset()
            torch.testing.assert_close(d.step(x[:,0].contiguous())[0],ref[:,0],rtol=6e-5,atol=8e-6)

if __name__=='__main__':check(*sys.argv[1:])
