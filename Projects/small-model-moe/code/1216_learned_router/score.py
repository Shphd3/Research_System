"""Score frozen predictions; ground-truth roles and labels never enter training or routing."""
import numpy as np
from scipy.special import log_expit
import torch

from panels import CODES, encode


def summarize(choice, outputs, truth, verbose=False):
    """Outputs are [route, item], choices [address]. All deployed predictions are hard."""
    j, y, g = truth['j'], truth['y'], truth['g']
    changed = y != truth['base'][j]
    hit = outputs[choice[:,None],j] == y
    r = (g != 0)
    sub = (g[:,None]>0) & ~changed
    acc = dict(tail=float(hit[changed].mean()), normal=float(hit[~r].mean()),
               unchanged=float(hit[~changed].mean()), all=float(hit.mean()),
               n=int(changed.sum()), correct=int(hit[changed].sum()),
               bypass=float((choice[r]==0).mean()), common_gate=float((choice[~r]==0).mean()))
    if sub.any():
        acc['retained'] = float(hit[sub].mean())
    if not verbose:
        return acc
    labels=np.unique(g[r])
    load=np.array([np.bincount(choice[g==i],minlength=len(outputs)) for i in labels])
    modal=load.argmax(1)
    hard=outputs[:,j[r]]
    correct=(hard == y[r][None])
    groups = g[r]
    mask=changed[r]
    mat=np.array([correct[:,mask & (groups[:,None]==i)].mean(1) for i in labels])
    same=groups[:,None]==groups[None]
    agree=choice[r,None]==choice[r][None]
    tri=np.tri(len(groups),k=-1,dtype=bool)
    acc.update(matrix=mat.tolist(),routes=load.tolist(),winner=modal.tolist(),
               same=float(agree[same & tri].mean()),different=float(agree[(~same) & tri].mean()),
               distinct=bool(len(set(modal))==len(labels) and 0 not in modal and (load.max(1)>=.75*load.sum(1)).all()),
               useful=bool(len(set(mat.argmax(1)))==len(labels) and (mat.max(1)>.8).all()),
               route_coverage=int(len(set(choice[r])-{0})),
               any_correct=float(correct.any(0)[mask].mean()),
               best_single=float(correct[:,mask].mean(1).max()))
    return acc


def permute_tail(choice,truth,seed):
    rng=np.random.default_rng(seed+9412)
    new=choice.copy()
    a=truth['g']!=0
    new[a]=rng.permutation(choice[a])
    assert np.array_equal(np.sort(choice),np.sort(new))
    return new


@torch.no_grad()
def operator(model,public):
    raw=model.logits(torch.tensor(CODES[public],dtype=torch.float32)[None])[0]
    z=raw.transpose(0,1).numpy()
    return encode(z),z


def nll_by_address(route,logits,truth):
    nll=-log_expit(logits[route[:,None],truth['j']] * CODES[truth['y']]).sum(-1)
    tail=truth['y']!=truth['base'][truth['j']]
    return float(nll[tail].mean()),float(nll[truth['g']==0].mean())


@torch.no_grad()
def history_scores(model,public,hx,hy,test,support,query,initial,seed,save):
    outputs,logits=operator(model,public)
    def route(x,y):
        return model.router(x,y).argmax(-1).numpy()
    newx=torch.tensor(CODES[public[support['j']]],dtype=torch.float32)
    newy=torch.tensor(CODES[support['y']],dtype=torch.float32)
    known=route(hx,hy)
    new=route(newx,newy)
    results={'seen': summarize(known,outputs,test,True),'new':summarize(new,outputs,query,True)}
    for i in range(newx.shape[1]):
        results[str(i)]=summarize(route(newx[:,:i],newy[:,:i]),outputs,query)
    results['shuffle']=summarize(permute_tail(new,query,seed),outputs,query)
    results['unpair']=summarize(route(newx,newy.roll(1,1)),outputs,query)
    rolled=newx.roll(1,1)
    results['keep_delta']=summarize(route(rolled,rolled+(newy-newx)),outputs,query)
    results['reset']=summarize(initial(newx,newy).argmax(-1).numpy(),outputs,query)
    results['new']['nll'],results['new']['normal_nll']=nll_by_address(new,logits,query)
    results['new']['public_exact']=float((public==test['base']).mean())
    if save:
        np.savez(save,public=public,pred=outputs,new=new,known=known,logits=logits,
                 initial=initial(newx,newy).numpy(),final=model.router(newx,newy).numpy())
    return results
