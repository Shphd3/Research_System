"""Compare the original full-length checkpoint validation to the author's BF16 measurement."""
from measure import *
@torch.inference_mode()
def native(step):
    ck=torch.load(IN/f'model_{step}.pt',weights_only=True,map_location='cpu',mmap=True)
    model=LoopedTransformer(Config()).eval()
    model.load_state_dict(ck['model'])
    model.cuda()
    results=[]
    for f in sorted(IN.glob('global-*bin')):
        x=np.fromfile(f,dtype='<u2')
        m=(len(x)-1)//4096
        for i in range(min(m,1024-len(results))):
            ids=torch.tensor(x[i*4096:(i+1)*4096+1].astype(np.int64),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(ids[None,:-1],4)
            loss=F.cross_entropy(logits[0].float(),ids[1:],reduction='none')
            results.append(loss.double().mean())
            del logits
            if len(results)%128==0:print(time.strftime('%T'),len(results),float(torch.stack(results).mean()),flush=True)
    assert len(results)==1024
    record=dict(step=step,n_seq=1024,targets=4194304,loss=float(torch.stack(results).mean()))
    print(record)
    (OUT/f'native_{step}.json').write_text(json.dumps(record))
if __name__=='__main__':native(int(sys.argv[1]))
