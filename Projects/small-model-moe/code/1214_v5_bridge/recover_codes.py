"""Replay 100 steps from the archived fixed-field seed, then verify against the actual saved parameters."""
from word_fit import *
def recover(folder,steps):
    d=WORK/folder;d.mkdir();seed(17211)
    k=17221
    orig=WORK/'wordsFixed1'/str(k)
    tr=Table('fixed','train')
    val=np.load(orig/'scores.npz')
    r=WORK/'wordsWarm1';j=next(q for q in json.load(open(r/'result.json'))['all'] if q['rep']=='fixed')['accepted']['row']
    z=torch.load(r/'fixed/accepted.pt',map_location='cuda',weights_only=False)
    assert z['source']==sha(WORK/'field2/bank.npz')
    x={b:t[j] for b,t in z['model'].items()}
    prev=torch.load(orig/'step100.pt',weights_only=False,map_location='cuda')
    spec=prev['conditions'];p=split(x,len(spec));rule=rates(spec)
    assert prev['seed']==k and prev['step']==100
    idx=0;losses=[];cnt=[]
    for a in range(steps):
        b=draw(tr,k,a+1,N)
        if a==0:
            np.savez_compressed(d/'first.npz',**{y:t.cpu().numpy() for y,t in b.items()})
        p,L,_=advance(tr,b,p,rule);losses.append(L)
        types=torch.where(b['k']>0,1+(b['k']-1)*12+b['p'],0)
        cnt.append(torch.zeros(25,device='cuda').scatter_add_(0,types,torch.ones_like(types,dtype=torch.float32)))
    losses=torch.stack(losses).cpu().numpy();delta=abs(losses-val['train'][:steps])
    err={b:float((v-prev['parameters'][b]).abs().max()) for b,v in p.items()} if steps==100 else {}
    counts=np.array_equal(torch.stack(cnt).cpu().numpy(),val['counts'][:steps])
    ok=bool(steps==100 and counts and max(err.values())<1e-5 and np.max(delta)<1e-5)
    audit=dict(seed=k,steps=steps,matched=ok,counts=bool(counts),torch_version=str(torch.__version__),device=torch.cuda.get_device_name(),
        processors=torch.cuda.get_device_properties(0).multi_processor_count,original=float(val['train'][0,0]),
        first=float(losses[0,0]),loss_error=float(delta.max()),params=err,sha=sha(d/'first.npz'),source=sha(Path(__file__)))
    print(audit,flush=True)
    dump(d/'checked.json',audit)
    return ok
if __name__=='__main__':recover(sys.argv[1],int(sys.argv[2]))
