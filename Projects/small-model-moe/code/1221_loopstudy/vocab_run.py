"""S8. Fresh semantic diagnostics for locked actions only."""
from engine import *
from innovation import parts,transform
from confirm import partial
from policy import family
@torch.inference_mode()
def run():
    setup()
    o,l=map(Path,sys.argv[1:3])
    doc=json.load(open(o/'vocab.json'));panel=doc['rows'];labels=gpu(doc['labels'])
    sel=json.load(open(l/'structure.json'))
    for case in sys.argv[3:]:
        dest=o/f'wide_{case}.npz'
        if dest.exists():continue
        clock=time.time();net,f=start(case);menu=sel[family(case)]
        chunks=[]
        for i in range(0,len(panel),128):
            p=from_part(net,f,panel[i:i+128],i==0)
            jj=torch.arange(128,device='cuda')^1
            assert torch.equal(p.idx[jj],p.idx)
            b=parts(p)
            inc={k:b[k] for k in ['A','B','source','V0']}
            for k in ['F','H','sameV']:
                name=menu[k] if k!='sameV' else 'V'+menu['F'][1:]
                inc[k]=p.project(8,p.xn,partial(p,name))-p.ao
            for j in [7,8]:
                alt=native_sdpa(p.q[j][jj],p.k,p.v,p.m8)
                inc['W'+str(j)]=p.project(8,p.xn,alt)-p.ao
            post=transform(p,inc)
            post.update(p.finish_many({'E':p.z,'D':p.d}))
            if i==0:
                assert (p.logits(post['A'])-p.logits(p.h9)).abs().mean()<1e-4
                print('verified',p.err)
            out={}
            for k,h in post.items():
                logits=p.logits(h)[:,0]
                out[k]=logits[:,None,labels]-logits.logsumexp(-1)[:,None,None]
            chunks.append(npdict(out))
        out=merge(dest,chunks)
        print(case,round(time.time()-clock,1),out['A'].shape,flush=True)
        del net,f
if __name__=='__main__':run()
