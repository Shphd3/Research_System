"""One-shot inference scan. Each line is one complete curve with paired document losses."""
from replay import load_model, Suffix, native, projection
from inputs import ROOT, MODEL, WEIGHT_SHA, RANKS, sha
from factor import CACHE, signature
from rankstats import effective_rank
from pathlib import Path
import argparse, torch, numpy as np, json, time

def write(path,record):
    path.write_text(json.dumps(record,allow_nan=False,indent=2))

def build_bank(net,out):
    bank={}
    spectra=[]
    for j in range(24):
        for b in 'QKVO':
            w=projection(net,j,b).weight
            with np.load(CACHE/f'{j}_{b}.npz') as f:
                assert f['sha'].item()==signature(w)
                u,v=torch.from_numpy(f['u']).cuda(),torch.from_numpy(f['v']).cuda()
                assert ((u@v)-w.double()).abs().max().item()<1e-9
                s=f['s']
                assert np.all(np.diff(s)<=0)
                spectra.append(dict(layer=j+1,block=b,erank=effective_rank(s*s),
                                    reconstruction=float(f['err']),sha=f['sha'].item(),
                                    energy=[float(np.sum(s[:k]**2)/np.sum(s**2)) for k in RANKS]))
                for k in RANKS[:-1]:
                    bank[j,b,k]=(u[:,:k]@v[:k,:]).bfloat16()
        if (j+1)%4==0:print('bank',j+1,time.strftime('%T'),flush=True)
    write(out/'weights.json',spectra)
    return bank

def collect_kv(samples,out):
    pairs=[]
    for t,j,b in samples[0]:
        X=torch.cat([p[t,j,b] for p in samples]).flatten(0,1).double()
        sim=None
        if t>0:
            prev=torch.cat([p[t-1,j,b] for p in samples]).flatten(0,1).double()
            sim=torch.nn.functional.cosine_similarity(X,prev,dim=1).mean().item()
        X-=X.mean(dim=0)
        cov=(X.T@X)/X.shape[0]
        pairs.append(dict(loop=t+1,layer=j+1,block=b,cosine=sim,positions=X.shape[0]))
        np.save(out/f'cov_{t+1}_{j+1}_{b}.npy',cov.cpu().numpy())
    write(out/'sites.json',pairs)

def curve(suffix,cache,y,baseline,bank,loop,layer,b):
    # The full rank point is the unchanged model. Check identity separately.
    indices=range(24) if layer==0 else [layer-1]
    rows=[]
    for k in RANKS[:-1]:
        changes={24*(loop-1)+j:(b,bank[j,b,k]) for j in indices}
        rows.append(suffix.run(cache,y,min(changes),changes))
    return torch.stack(rows+[baseline])-baseline

@torch.inference_mode()
def main(out):
    out.mkdir(exist_ok=False)
    torch.manual_seed(1216)
    t0=time.monotonic()
    X=torch.from_numpy(np.load(ROOT/'input/panels.npy')).cuda()
    assert X.shape==(32,129) and len(torch.unique(X,dim=0))==32
    assert sha(ROOT/'input/panels.npy')==json.loads((ROOT/'input/panels.json').read_text())['sha256'][str(ROOT/'input/panels.npy')]
    net=load_model()
    print('weights verified',time.strftime('%T'))
    meta={f.name:sha(f) for f in list(Path(__file__).parent.glob('*.py'))+
          list(MODEL.glob('*.py'))+[MODEL/'config.json',ROOT/'input/panels.npy']}
    meta.update(model=WEIGHT_SHA,torch=torch.__version__,device=torch.cuda.get_device_name(),
                ranks=RANKS,impl=net.config._attn_implementation)
    write(out/'meta.json',meta)
    panels={}
    for key,xx in zip(('A','B'),X.chunk(2)):
        baseline,cache,kv=native(net,xx,observe=True)
        assert len(kv)==192 and torch.isfinite(baseline).all()
        panels[key]=(xx,baseline,cache,kv)
        print('baseline',key,baseline.mean().item(),len(kv),time.strftime('%T'))
    collect_kv([p[3] for p in panels.values()],out)
    for _,_,_,kv in panels.values():kv.clear()
    print('covariance ready',time.strftime('%T'))
    bank=build_bank(net,out)
    g=Suffix(net,panels['A'][2])
    for key,(xx,base,cache,kv) in panels.items():
        checks=g.verify(xx,cache,base,{
            'single_K':{59:('K',bank[11,'K',128])},
            'loop_V':{n:('V',bank[n%24,'V',1536]) for n in range(72,96)}})
        write(out/f'base_{key}.json',dict(baseline=base.tolist(),checks=checks))
    print('validated',time.strftime('%T'),torch.cuda.max_memory_allocated()/1e9)
    nlines=0
    with (out/'curves.jsonl').open('x',buffering=1) as stream:
        for layer in range(25):
            for loop in (4,1,3,2):
                for b in 'KVQO':
                    for key in (('A','B') if not layer else ('A',)):
                        xx,base,cache,_=panels[key]
                        values=curve(g,cache,xx[:,1:],base,bank,loop,layer,b)
                        assert torch.isfinite(values).all()
                        line=dict(panel=key,layer=layer,loop=loop,block=b,delta=values.tolist())
                        stream.write(json.dumps(line,allow_nan=False)+'\n')
                        nlines+=1
                        if nlines%8==0:
                            print(nlines,'/416',time.strftime('%T'),round(time.monotonic()-t0,1),flush=True)
    assert nlines==416
    assert all(torch.equal(projection(net,j,b).weight,w) for (j,b),w in g.orig.items())
    for xx,base,_,_ in panels.values():assert torch.equal(native(net,xx)[0],base)
    write(out/'done.json',dict(rows=nlines,seconds=time.monotonic()-t0,
          peak_GB=torch.cuda.max_memory_allocated()/1e9,restored=True,sha=sha(out/'curves.jsonl')))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='scan')
    main(ROOT/ap.parse_args().run)
