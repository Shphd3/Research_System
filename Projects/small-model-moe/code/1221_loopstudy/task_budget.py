"""Apply exactly the natural-data head choices to the semantic diagnostic."""
from engine import *
from confirm import partial
from policy import family
from innovation import parts,transform
def runbatch(net,f,part,labels,sel):
    p=from_part(net,f,part)
    bs=parts(p)
    inc={k:bs[k] for k in ['A','B','source','V0']}
    for name in ['F','H','G','V','sameV']:
        key=sel[name] if name!='sameV' else 'V'+sel['F'][1:]
        inc[name]=p.project(8,p.xn,partial(p,key))-p.ao
    f=p.r8[...,128:]
    inc['drop0']=p.project(8,p.xn,torch.cat([torch.zeros_like(f),f],-1))-p.ao
    post=transform(p,inc)
    out={}
    for name,h in post.items():
        z=p.logits(h)[:,0]
        out[name]=z[:,labels]-z.logsumexp(-1)[:,None,None]
    return npdict(out)
@torch.inference_mode()
def main():
    setup()
    o,l=map(Path,sys.argv[1:3])
    panel=json.load(open(o/'cross.json'));labels=gpu(json.load(open(o/'labels.json'))['labels'])
    selected=json.load(open(l/'structure.json'))
    for case in sys.argv[3:]:
        dest=o/f'task_{case}.npz'
        if dest.exists():continue
        tm=time.time()
        net,f=start(case)
        chunks=[runbatch(net,f,panel[i:i+128],labels,selected[family(case)]) for i in range(0,len(panel),128)]
        out=merge(dest,chunks);base=np.load(o/f'cross_{case}.npz')
        old=np.load(o/f'ask_{case}.npz')
        err=max([np.abs(out[k]-base[k]).mean() for k in 'AB']+[np.abs(out['source'][:2048]-old['source']).mean()])
        print(case,out['A'].shape,round(time.time()-tm,2),float(err),flush=True)
        assert err<1e-4
        del net,f
if __name__=='__main__':main()
