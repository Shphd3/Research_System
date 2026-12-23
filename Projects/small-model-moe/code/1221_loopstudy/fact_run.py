"""S1/S2. Primary and all controls are computed in the same replay."""
from engine import *
O=Path(sys.argv[1])
facts=json.loads((O/'facts.json').read_text())
labels=gpu(json.loads((O/'labels.json').read_text())['labels'])
def replay(net,f,part,verify):
    p=from_part(net,f,part,verify)
    ix=torch.arange(len(part),device='cuda')
    hs=p.states()
    more={}
    for kind,delta in [('att',p.ar),('moe',p.moe),('all',p.h8-p.z)]:
        for name,mask in [('syn',4),('date',2),('opp',5),('rnd',5)]:
            dx=delta[ix^mask]-delta
            if name=='rnd':
                dx=F.normalize(torch.randn_like(dx),dim=-1)*dx.norm(dim=-1,keepdim=True)
            key=kind+'_'+name
            if kind=='att':more[key]=p.d+dx
            else:hs[key]=p.h8+dx
    y=torch.cat(list(more.values()))
    y=y+p.ffn(8,y,[a.repeat(len(more),1,1) for a in p.s])
    hs.update(zip(more,y.chunk(len(more))))
    post=p.finish_many(hs)
    if verify:
        print('replay',p.err,flush=True)
        assert (post['A']-p.h9).abs().mean()<1e-4
        for k in ['D','B','att_opp']:
            assert (post[k]-p.finish(hs[k])).abs().mean()<1e-4
        for i in (0,1,2,3,4,5):
            a=part[i];b=part[i^5]
            assert a['g']==b['g'] and a['side']!=b['side'] and a['style']!=b['style'] and a['noise']==b['noise']
    res={'track':p.track}
    for k in 'ABDFE':
        post['fixed_'+k]=hs[k]+p.r9
        res['h_'+k]=hs[k][:,0]
    for k,v in post.items():
        t=p.logits(v)[:,0]
        res[k]=t[:,labels]-t.logsumexp(-1)[:,None,None]
    return npdict(res)
@torch.inference_mode()
def run():
    setup()
    for case in sys.argv[2:]:
        clock=time.time()
        if all((O/f'{case}_{task}.npz').exists() for task in ['one','two']):continue
        net,f=start(case);print('loaded',case,round(time.time()-clock,1))
        for task in ['one','two']:
            dest=O/f'{case}_{task}.npz'
            if dest.exists():continue
            torch.manual_seed(18012)
            panel=[r for r in facts if r['task']==task]
            chunks=[]
            for i in range(0,len(panel),128):
                chunks.append(replay(net,f,panel[i:i+128],i==0))
            out=merge(dest,chunks)
            print(case,task,out['A'].shape,round(time.time()-clock,2))
        del net,f
if __name__=='__main__':run()
