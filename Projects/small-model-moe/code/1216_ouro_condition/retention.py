"""Frozen Ouro. O/N replay one question token. M blocks its outgoing reads."""
from contextlib import nullcontext
from itertools import product
from when import channels,MODES,data
from exits import capture_state,next_round,pack,baseline,load_model,torch,ROOT,prompts,np,json,Path,sha,WEIGHT_SHA
from silent_path import hide_column
import time,sys

OLD={'OOO':'old','NNN':'all','NOO':'second','ONO':'third','OON':'fourth','NNO':'early'}
PATHS=[''.join(p) for p in product('ON','ONM','ONM')]
for path in PATHS:
    new_steps=''.join(str(i+2) for i,c in enumerate(path) if c=='N')
    MODES[path]=(new_steps,new_steps)

def trajectory(net,h,kw,code,s,mask='---'):
    readouts=[]
    for t,c in enumerate(mask,1):
        with hide_column(s) if c=='M' else nullcontext():
            h=next_round(net,h,kw,t)
        z=capture_state(net,h)
        readouts.append(pack(z,code))
    return torch.stack(readouts,1),z

@torch.inference_mode()
def check(tag):
    prev=ROOT/'r4x'
    meta=json.loads((prev/'done.json').read_text())['meta']
    assert WEIGHT_SHA==meta['model']
    out=ROOT/tag
    out.mkdir(exist_ok=False)
    log={key:sha(Path(__file__).with_name(key)) for key in
         ['exits.py','when.py','instrument.py','silent_path.py','retention.py']}
    log.update(reference=sha(prev/'done.json'),model=WEIGHT_SHA,paths=PATHS)
    (out/'meta.json').write_text(json.dumps(log,indent=2))
    net=load_model()
    for panel,bank,left,form,source in [('repeat','main',128,0,'repeat'),('original','main',0,0,'when'),('wording','wording',0,3,'repeat')]:
        a=prompts(data(source),form,0)
        assert sha(ROOT/(source+'.json'))==meta['original' if source=='when' else 'repeat']
        with np.load(prev/(bank+'.npz')) as ref:
            assert all(np.array_equal(ref[key][left:left+128],v) for key,v in a.items())
        s=int(a['loc'][0,0])
        assert (a['loc'][:,0]==s).all()
        path=ROOT/'r2'/f'{bank}_bank.npz'
        assert sha(path)==meta[bank]
        d=torch.tensor(np.load(path)['shop'][:,0,s-a['loc'].min()],device='cuda')
        for k in range(0,128,16):
            x,code,cell=[torch.as_tensor(a[key][k:k+16],device='cuda') for key in ('x','code','cell')]
            base,cache=baseline(net,x,[24])
            h=cache[24]; edit=h.clone(); sid=cell[:,0]
            edit[:,s]=(h[:,s].float()+(d[sid^1]-d[sid])).to(h.dtype)
            assert ((h!=edit).any(2).sum(1)==1).all()
            src=[{},{}];free={};steps={};res={}
            for branch,state,store in zip(('OOO','NNN'),(h,edit),src):
                with channels(net,s,output=store):
                    free[branch]=trajectory(net,state,cache['common'],code,s)
            assert torch.equal(base,free['OOO'][1])
            with np.load(prev/f'{bank}_{left+k:03d}.npz') as old:
                for pattern in PATHS:
                    with channels(net,s,source=src,mode=pattern):
                        entry,z=trajectory(net,h,cache['common'],code,s,pattern)
                    for t in (1,2):
                        prefix=pattern[:t]
                        assert torch.equal(steps.setdefault(prefix,entry[:,t-1]),entry[:,t-1])
                    if pattern in free:
                        assert torch.equal(entry,free[pattern][0]) and torch.equal(z,free[pattern][1])
                    if pattern in OLD:
                        assert np.array_equal(entry[:,-1,0].cpu().numpy(),old[OLD[pattern]])
                    if pattern in ('NMM','NNM','OMM','OOM'):
                        # Hidden store channel must not leak even with the opposite K/V underneath.
                        other=pattern.replace('M','N')
                        with channels(net,s,source=src,mode=other):
                            pair,z2=trajectory(net,h,cache['common'],code,s,pattern)
                        assert torch.equal(z,z2) and torch.equal(entry,pair)
                    res[pattern]=entry.cpu().numpy()
            np.savez(out/f'{panel}_{k:03d}.npz',**res)
            print(panel,k+16,time.strftime('%T'),flush=True)
        (out/f'{panel}.json').write_text(json.dumps(dict(old=OLD,mask_checks=True,n=128)))
    (out/'done.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':check(sys.argv[1])
