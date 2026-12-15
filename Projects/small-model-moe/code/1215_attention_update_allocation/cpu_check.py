"""CPU implementation qualification on two development docs. No GPU, no selection."""
from qwen import *
import os,time
from split import check_math
native.hide_unavailable_extensions()
def test():
    base=Path(os.environ['ROOT'])
    print(check_math(),flush=True)
    bank=qa_bank(base)
    flips=[flip(r) for r in bank]
    print('qa',len(bank),sum(len(r['ids'])!=len(b['ids']) for r,b in zip(bank,flips)),flush=True)
    t=time.monotonic()
    model=Model(device='cpu')
    tok,docs=load_doc(base,'sae_dev',2)
    print('model',time.monotonic()-t,model.verify(tok),flush=True)
    x=model.data(tok)
    with torch.no_grad():
        h=model.parent(input_ids=torch.tensor(tok[:,:-1]),use_cache=False).logits
        l=F.cross_entropy(h.reshape(-1,h.shape[-1]),x['y'].flatten(),reduction='none')
        m,_=model.loss(x)
        err=(l-m.flatten()).abs().max().item()
        assert err<1.e-3,err
        print('HF native',err,time.monotonic()-t,flush=True)
    q=model.qa(bank[:2])
    params,g=model.initial()
    loss,aux=model.loss(q,params,g,diag=True)
    gw,ge=torch.autograd.grad(loss.mean(),params)
    err=float((gw-ge.sum(0)).norm()/gw.norm())
    print('qa grad',err,loss.tolist(),aux['margin'].tolist(),time.monotonic()-t,flush=True)
    assert err<1e-4
if __name__=='__main__':test()
