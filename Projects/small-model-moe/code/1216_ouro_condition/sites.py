"""Independent position follow-up. No access to new table labels in the operation estimates."""
from instrument import torch, F, baseline, replay, direct_check
from replay import load_model
from inputs import sha, WEIGHT_SHA
from tables import ROOT, prompts, np, json, Path
from run import data
import time,sys
ARMS=['base','shop','item','both','reverse','lastboth','queryboth','queryshop',
      'twocopy','rest','end','spanshop','spanitem','spanboth','spanreverse']
ARMS += [f'{a}{k}' for a in ['randboth','randshop','randspan'] for k in range(4)]

def directions(net,form,hists,taps):
    source=[]
    for frequency in hists:
        a=prompts(data('source'),form,frequency)
        length=a['x'].shape[1]-int(a['loc'].min())
        states=[]
        for x in torch.as_tensor(a['x'],device='cuda').split(32):
            _,s=baseline(net,x,taps)
            states.append(torch.stack([s[t][:,-length:] for t in taps],dim=1))
        source.append(torch.cat(states).double())
    states=torch.stack(source).mean(0)
    cell=torch.as_tensor(a['cell'],device='cuda')
    idx=cell[:,0]*16+cell[:,1]
    freq=torch.bincount(idx,minlength=128)
    assert int((freq==4).sum())==96 and int((freq==0).sum())==32
    means=states.new_zeros(128,len(taps),length,2048)
    means.index_add_(0,idx,states/4)
    means=means.view(8,16,len(taps),length,2048)
    return (means.sum(1)/12).float(),(means.sum(0)/6).float(),freq

def run(net,out,name,form,hist,taps,rows,bank):
    folder=out/name
    folder.mkdir()
    a=prompts(rows,form,hist)
    np.savez(folder/'input.npz',**a)
    dshop,ditem,cnt=bank
    length=dshop.size(2)
    left=a['x'].shape[1]-length
    ishop,iitem=(a['loc'][0]-left).tolist()
    assert min(ishop,iitem)==0 and max(ishop,iitem)<length-1 and ishop!=iitem
    rng=torch.Generator(device='cuda').manual_seed(18823)
    for k in range(0,len(a['x']),16):
        x,code,pos,coords=[torch.tensor(a[v][k:k+16],device='cuda') for v in ['x','code','pos','cell']]
        ix=torch.arange(len(x),device='cuda')
        base,cache=baseline(net,x,taps)
        sid,iid=coords.T
        assert (cnt[sid*16+iid]==0).all()
        assert torch.equal(x[:,:left],x[ix^3,:left])
        result={}
        for j,start in enumerate(taps):
            z=cache[start]
            assert torch.equal(z[:,:left],z[ix^3,:left])
            h=z[:,left:].float()
            db=dshop[sid^1,j]-dshop[sid,j]
            di=ditem[iid^1,j]-ditem[iid,j]
            b=torch.zeros_like(db); b[:,ishop]=db[:,ishop]
            i=torch.zeros_like(di); i[:,iitem]=di[:,iitem]
            end=torch.zeros_like(h);end[:,-1]=(db+di)[:,-1]
            ops={'shop':b,'item':i,'both':b+i,'reverse':-b-i,'end':end,
                 'spanshop':db,'spanitem':di,'spanboth':db+di,'spanreverse':-db-di}
            for rep in range(4):
                u=F.normalize(torch.randn(h.shape,device='cuda',generator=rng),dim=2)
                for key,delta in [('randboth',b+i),('randshop',b),('randspan',db+di)]:
                    v=u*delta.norm(dim=-1,keepdim=True)
                    assert torch.allclose(v.norm(dim=-1),delta.norm(dim=-1),atol=1e-5,rtol=2e-5)
                    ops[key+str(rep)]=v
            alt=h[ix^3]
            copies={'base':h,'queryboth':alt,'queryshop':h[ix^2]}
            for arm,locs in [('lastboth',[-1]),('twocopy',[ishop,iitem]),('rest',[q for q in range(length) if q not in (ishop,iitem)])]:
                u=h.clone();u[:,locs]=alt[:,locs];copies[arm]=u
            store={key:[] for key in ['choice','attention','logit','top','ties']}
            for arm in ARMS:
                state=z.clone()
                state[:,left:]=(h+ops[arm] if arm in ops else copies[arm]).to(z.dtype)
                if arm in ('shop','item','both'):
                    permitted=[left+ishop] if arm=='shop' else [left+iitem] if arm=='item' else [left+ishop,left+iitem]
                    changed=(state!=z).any(2)
                    assert changed[:,permitted].all() and changed.sum()==len(x)*len(permitted)
                logits,w=replay(net,start,state,cache['common'],pos)
                if k==0 and arm in ('shop','both','spanboth') and start in (24,72):
                    assert torch.equal(logits,direct_check(net,x,start,state))
                if arm in ('base','queryshop','queryboth'):
                    assert torch.equal(logits,base[ix^{'base':0,'queryshop':2,'queryboth':3}[arm]])
                best=logits.argmax(1);tok=code==best[:,None]
                store['choice'].append(torch.where(tok.any(1),tok.long().argmax(1),-1))
                store['attention'].append(w)
                store['logit'].append(logits.gather(1,code).float())
                store['top'].append(best)
                store['ties'].append((logits==logits.max(1,keepdim=True).values).sum(1))
            for key,vals in store.items():
                v=torch.stack(vals,1)
                assert torch.isfinite(v).all()
                result[f'{start}_{key}']=v.cpu().numpy()
        np.savez(folder/f'b{k:03d}.npz',**result)
        print(name,k+16,'/',len(a['x']),time.strftime('%T'),flush=True)
    (folder/'done.json').write_text(json.dumps(dict(rows=len(rows),form=form,history=hist,
                                      taps=taps,arms=ARMS,maxerr=0)))
@torch.inference_mode()
def main(tag):
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    meta={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    meta.update({p.name:sha(p) for p in ROOT.glob('*.json')})
    meta.update(model=WEIGHT_SHA,torch=torch.__version__,device=torch.cuda.get_device_name())
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    net=load_model()
    print('verified',time.strftime('%T'))
    rows=data('position')
    for form,hists,n,taps,names in [(0,[0],64,[24,72,48],['main']),(3,[0],32,[24,72],['wording']),
                                    (0,[1,2],32,[24,72],['history','flip'])]:
        bank=directions(net,form,hists,taps)
        print('source bank',names,time.strftime('%T'))
        np.savez(out/(names[0]+'_bank.npz'),shop=bank[0].cpu().numpy(),item=bank[1].cpu().numpy())
        for hist,name in zip(hists,names):run(net,out,name,form,hist,taps,rows[:n],bank)
        if form==0 and n==64:
            shifted=[dict(r,codes=r['codes'][1:]+r['codes'][:1]) for r in rows[:32]]
            run(net,out,'codes',form,0,taps,shifted,bank)
    print('DONE',time.strftime('%T'),torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':main(sys.argv[1])
