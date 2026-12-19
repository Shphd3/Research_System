"""Frozen panel replication, with counterfactuals on one physical call only."""
from instrument import torch, F, baseline, replay, direct_check
from replay import load_model
from inputs import sha, WEIGHT_SHA
from tables import ROOT, prompts, make, np, json, Path
import time,sys

TAPS=[24,72,48,6,12,18]
ARMS=['base','shop','item','both','reverse','lastshop','lastboth','queryshop','queryboth']
ARMS +=[f'{name}{i}' for name in ('randshop','randboth') for i in range(4)]
def data(name):
    return json.loads((ROOT/(name+'.json')).read_text())
def collect(net,form,histories,taps):
    hiddens=[]
    for hist in histories:
        src=prompts(data('source'),form,hist)
        rows=[]
        for x in torch.as_tensor(src['x'],device='cuda').split(32):
            _,a=baseline(net,x,taps,False)
            rows.append(torch.stack([a[t] for t in taps],1))
        hiddens.append(torch.cat(rows).double())
    H=torch.stack(hiddens).mean(0)
    ids=torch.as_tensor(src['cell'],device='cuda')
    code=ids[:,0]*16+ids[:,1]
    n=torch.bincount(code,minlength=128)
    assert (n.eq(4).sum()==96).item() and (n.eq(0).sum()==32).item()
    mu=H.new_zeros(128,len(taps),2048)
    mu.index_add_(0,code,H/4)
    mu=mu.view(8,16,len(taps),2048)
    # Means over disjoint items and shops. Both endpoints have identical support.
    return (mu.sum(1)/12).float(),(mu.sum(0)/6).float(),n

def donor_changes(bank,coords,j):
    shop,item,n=bank
    s,i=coords.T
    assert (n[s*16+i]==0).all() and (s==s[torch.arange(len(s),device=s.device)^1]).all()
    return shop[s^1,j]-shop[s,j],item[i^1,j]-item[i,j]

def run_panel(net,out,name,form,hist,taps,rows,bank):
    folder=out/name
    folder.mkdir()
    a=prompts(rows,form,hist)
    np.savez(folder/'input.npz',**a)
    rng=torch.Generator(device='cuda').manual_seed(4701)
    maxerr=0
    size=16
    for k in range(0,len(a['x']),size):
        x,code,pos,coords=[torch.tensor(a[v][k:k+size],device='cuda') for v in ['x','code','pos','cell']]
        assert len(x)==size
        base,cache=baseline(net,x,taps)
        kwargs=cache['common']
        ix=torch.arange(len(x),device='cuda')
        # Only the suffix from the first possibly differing query token is replaced.
        first=int(a['loc'][0].min())
        assert torch.equal(x[:,:first],x[ix^3,:first])
        result={}
        for j,start in enumerate(taps):
            z=cache[start]
            assert torch.equal(z[:,:first],z[ix^3,:first])
            dc,di=donor_changes(bank,coords,j)
            noise=F.normalize(torch.randn(len(x),4,2048,generator=rng,device='cuda'),dim=2)
            changes={'shop':dc,'item':di,'both':dc+di,'reverse':-dc-di}
            for kind,v in [('randshop',dc),('randboth',dc+di)]:
                for i in range(4):
                    alt=noise[:,i]*v.norm(dim=1,keepdim=True)
                    assert torch.allclose(alt.norm(dim=1),v.norm(dim=1),atol=1e-5,rtol=2e-5)
                    changes[kind+str(i)]=alt
            decisions=[];attns=[];margins=[];top=[];ties=[]
            for arm in ARMS:
                state=z.clone()
                if arm in changes:
                    state[:,-1]=(z[:,-1].float()+changes[arm]).to(z.dtype)
                elif arm!='base':
                    bit=2 if arm.endswith('shop') else 3
                    left=first if arm.startswith('query') else -1
                    state[:,left:]=z[ix^bit,left:]
                logits,w=replay(net,start,state,kwargs,pos)
                if k==0 and arm in ('shop','both') and start in (24,72):
                    ref=direct_check(net,x,start,state)
                    assert torch.equal(logits,ref),(name,start,arm,(logits-ref).abs().max().item())
                if arm in ('base','queryshop','queryboth'):
                    expected=base[ix^{'base':0,'queryshop':2,'queryboth':3}[arm]]
                    maxerr=max(maxerr,(expected-logits).abs().max().item())
                    assert torch.equal(logits,expected),(name,start,arm,maxerr)
                best=logits.argmax(1)
                tok=(code==best[:,None])
                decisions.append(torch.where(tok.any(1),tok.long().argmax(1),-1))
                top.append(best)
                ties.append((logits==logits.max(1,keepdim=True).values).sum(1))
                margins.append(logits.gather(1,code).float())
                attns.append(w)
            for key,vs in zip(['choice','attention','logit','top','ties'],[decisions,attns,margins,top,ties]):
                v=torch.stack(vs,1)
                assert torch.isfinite(v).all()
                result[f'{start}_{key}']=v.cpu().numpy()
            result[f'{start}_norms']=torch.stack([dc.norm(dim=1),di.norm(dim=1),(dc+di).norm(dim=1)],1).cpu().numpy()
        np.savez(folder/f'b{k:03d}.npz',**result)
        print(name,k+size,'/',len(a['x']),'error',maxerr,time.strftime('%T'),flush=True)
    (folder/'done.json').write_text(json.dumps(dict(rows=len(rows),form=form,history=hist,
                                      taps=taps,arms=ARMS,maxerr=maxerr)))
@torch.inference_mode()
def main(tag):
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    meta={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    meta.update({p.name:sha(p) for p in ROOT.glob('*.json')})
    meta.update(model=WEIGHT_SHA,torch=torch.__version__,device=torch.cuda.get_device_name())
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    net=load_model()
    print('verified',time.strftime('%T'),flush=True)
    test=data('test')
    for form,hists,n,taps,names in [(0,[0],64,TAPS,['main']),(3,[0],32,[24,72],['wording']),
                                    (0,[1,2],32,[24,72],['history','flip'])]:
        bank=collect(net,form,hists,taps)
        print('source bank',names,time.strftime('%T'))
        np.savez(out/(names[0]+'_bank.npz'),shop=bank[0].cpu().numpy(),item=bank[1].cpu().numpy())
        for hist,name in zip(hists,names):
            run_panel(net,out,name,form,hist,taps,test[:n],bank)
    print('DONE',time.strftime('%T'),torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':main(sys.argv[1])
