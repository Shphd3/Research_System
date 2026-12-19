"""The same positional denominator is used for every model and checkpoint."""
from universal import *
from a0_inputs import BASE,TOKENS
import torch
import torch.distributed as dist
from torch.nn import functional as F

def panels():
    tokens=np.load(BASE/'eval.npy')
    assert sha(BASE/'eval.npy')=='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
    words=np.load(BASE/'words.npy')
    assert len(tokens)==2097153 and words.shape==(1024,2048)
    xx=tokens[:-1].reshape(1024,2048)
    yy=tokens[1:].reshape(1024,2048)
    prior=np.zeros_like(words,dtype=bool)
    for j,(x,y) in enumerate(zip(xx,yy)):
        z=np.r_[x,y[-1]]
        first=np.unique(z,return_index=True)[1]
        prior[j]=True
        prior[j,first[first>0]-1]=False
    rare=(words==2)
    return dict(all=np.ones_like(prior),common=words==0,middle=words==1,
                tail=rare,tail_first=rare&~prior,tail_seen=rare&prior)

def aggregates(loss):
    p=panels()
    assert loss.shape==(1024,2048) and np.isfinite(loss).all()
    return {k:dict(count=int(z.sum()),nll=float(loss[z].mean(dtype=np.float64))) for k,z in p.items()}

@torch.no_grad()
def heldout(m,folder,step,token_count,writer=None):
    rank=dist.get_rank()
    device=m.embed.weight.device
    was=m.training
    m.eval()
    before=[z.moe.load_bias.clone() for z in m.blocks]
    raw=np.load(BASE/'eval.npy')
    losses=torch.zeros((1024,2048),device=device)
    ids=np.arange(rank,1024,dist.get_world_size())
    for i in range(0,len(ids),2):
        b=ids[i:i+2]
        j=b[:,None]*2048+np.arange(2048)
        x=torch.as_tensor(raw[j],device=device)
        y=torch.as_tensor(raw[j+1],device=device).flatten()
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            _,h=m.forward_features(x)
            loss=torch.cat([F.cross_entropy(F.linear(a,m.output_weight).float(),t,reduction='none')
                            for a,t in zip(h.flatten(0,1).split(128),y.split(128),strict=True)])
        losses[torch.as_tensor(b,device=device)]=loss.view(-1,2048)
    assert all(torch.equal(a,x.moe.load_bias) for a,x in zip(before,m.blocks))
    dist.reduce(losses,dst=0)
    m.train(was)
    if rank==0:
        arr=losses.cpu().numpy()
        assert (arr>=0).all()
        stem='heldout_%09d'%step
        np.savez_compressed(folder/(stem+'.npz'),loss=arr,seq_ids=np.arange(len(arr)),tokens=token_count)
        stats=aggregates(arr)
        if writer is not None:
            for k,v in stats.items():
                writer.add_scalar('tokens/eval_'+k,v['nll'],token_count)
                writer.add_scalar('updates/eval_'+k,v['nll'],step)
            writer.flush()
        save(folder/(stem+'.json'),dict(sha=sha(folder/(stem+'.npz')),step=step,tokens=token_count,metrics=stats,
            source=sha(BASE/'eval.npy'),bias_unchanged=True))
        print('EVAL',step,token_count,stats,flush=True)
    dist.barrier()

