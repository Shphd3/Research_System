"""Frozen counterfactuals on saved SS-P6b models, including label and support controls."""
from functools import lru_cache
from itertools import product, permutations
import argparse
import sys
import shutil

import torch
import numpy as np
import pandas as pd

from sources import *


@lru_cache(maxsize=1)
def permutations_by_stratum():
    # Overall label names are arbitrary. Keep stratum 0 fixed and enumerate all
    # 24**3 relative assignments in the other three.
    perm = np.array(list(permutations(range(4))),dtype=int)
    ix = np.array(list(product(np.arange(len(perm)),repeat=3)))
    p = perm[np.c_[np.zeros(len(ix),int),ix]]
    inverse = np.argsort(p,axis=2)
    align = np.take_along_axis(inverse[:,None,:,:],p[:,:,None,:],3)
    assert align.shape==(24**3,4,4,4)
    assert (align[0]==np.arange(4)).all()
    return align


def score_perm(s):
    # s[h1,h2,i,j] is the gain for treating donor label j as the counterpart
    # of recipient label i, with dimension h held fixed on the donor side.
    if s.ndim==2:
        perm = np.array(list(permutations(range(4))))
        return s[np.arange(4),perm].sum(1)
    index = permutations_by_stratum()
    vals = np.take_along_axis(s[None],index[...,None],axis=-1)
    return vals.reshape(len(index),-1).sum(1)


def effects(probs,gold,original):
    # probabilities [recipient, donor, x, surface, y]
    ix = np.broadcast_to(gold[:,None,:,None,None],(*probs.shape[:-1],1))
    correct = probs.argmax(-1)==ix[...,0]
    nll = -np.log(np.take_along_axis(probs,ix,axis=-1)[...,0].clip(1e-10))
    return np.stack((correct.mean(3),nll.mean(3),(correct&original[:,None]).mean(3)),3)


@torch.no_grad()
def recompute(folder,v,act,cell,ck,decompose=False):
    # Import the actual frozen source, including optional score transformations.
    from ss_model import build
    from ss_likelihood import expert, normalise
    model = build(ck['config']['mode'])
    model.load_state_dict(ck['model'],strict=True)
    model.eval()
    plans = v['names']
    rows = v['test_rows'][8192:].reshape(16,512)
    xx = v['test_raw'][8192:].reshape(16,16,32)
    assert (rows==rows[0]).all() and (xx==np.arange(16)[None,:,None]).all()
    features = torch.from_numpy(act['test'][rows[0]])
    ids = torch.as_tensor(plans,dtype=torch.long)
    out = model(features.expand(16,-1,-1).reshape(-1,96),ids[4:].repeat_interleave(512))
    pred = out['logits'].argmax(-1).reshape(16,16,32)
    saved = ck['outputs']['review']
    true_values = v[cell][4:]
    correct = pred.numpy()==true_values[:,:,None]
    pred_error = int((pred.numpy().ravel()!=saved['pred'][8192:]).sum())
    nll = -out['logits'].gather(1,torch.as_tensor(true_values).reshape(-1,1).repeat_interleave(32,0))
    max_nll_error = float(np.abs(nll.numpy().ravel()-saved['nll'][8192:]).max())
    assert pred_error==0 and max_nll_error<1.e-4
    gate = model(features[:20],ids)['soft_routes']
    assert torch.allclose(out['soft_routes'],gate[4:].repeat_interleave(512,0),atol=1e-6)
    # Per-child direct gates always remain at their recipient values.
    bank = model.bank
    z = normalise(model.words(ids))
    keep = torch.sigmoid(1.+2*bank.refine(z))[4:]
    x = normalise(model.read(features))
    first = model.pred(normalise(x+expert(x,bank.w1[:4],bank.w2[:4]))).softmax(-1)
    conditional = torch.einsum('ag,gxy->axy',gate[:,:4],first)
    change = model.matrix()
    blend = keep[:,:,None,None]*torch.eye(16)[None,None]+(1-keep[:,:,None,None])*change[None]
    operator = torch.einsum('dg,agij->adij',gate[4:,4:],blend)
    native = operator[torch.arange(16),torch.arange(16)]
    old_and_early = torch.einsum('dxi,aij->adxj',conditional,native).reshape(16,20,16,32,16)
    late = torch.einsum('axi,adij->adxj',conditional[4:],operator).reshape(16,16,16,32,16)
    for output,offset in [(old_and_early,4),(late,0)]:
        own = output[torch.arange(16),torch.arange(16)+offset]
        torch.testing.assert_close(out['logits'].exp(),own.reshape(-1,16),atol=2.e-6,rtol=2.e-6)
        torch.testing.assert_close(own.argmax(-1),pred)
    early = effects(old_and_early.numpy(),true_values,correct)
    after = effects(late.numpy(),true_values,correct)
    native = early[np.arange(16),4+np.arange(16)]
    check = dict(pred_error=pred_error,max_nll_error=max_nll_error)
    if decompose:
        weighted = (1.-keep)[:,None,:]*gate[None,4:,4:]
        mass = weighted.sum(-1)
        assert (mass>1.e-10).all()
        norm = weighted / mass[:,:,None]
        ops = torch.einsum('adg,gij->adij',norm,change)
        row = torch.arange(16)
        def mix(strength,functions):
            s = strength[...,None,None]
            return (1.-s)*torch.eye(16)+s*functions
        torch.testing.assert_close(mix(mass,ops),operator,atol=2.e-6,rtol=2.e-6)
        control = {}
        for label,matrix in [('fixed_mass',mix(mass[row,row,None],ops)),
                             ('only_mass',mix(mass,ops[row,row][:,None]))]:
            px = torch.einsum('axi,adij->adxj',conditional[4:],matrix).reshape(16,16,16,32,16)
            torch.testing.assert_close(px[row,row].argmax(-1),pred)
            control[label] = effects(px.numpy(),true_values,correct)
        check['direct_shift'] = float((mass-mass[row,row,None]).abs().mean())
        check['native_direct'] = float(1.-mass[row,row].mean())
        return native,early[:,4:],early[:,:4],control,check
    return native,early[:,4:],early[:,:4],after,check


def donor_data(v,cell):
    p,g = v['p'],v['g']
    y0 = v['bases'][int(cell[3]),p]
    visible = v['allowed']
    # Did the donor observe the particular input to the transition function?
    seen_intermediate = np.take_along_axis(visible,np.argsort(y0,axis=1),axis=1)
    return p,g,y0,visible,seen_intermediate


def summaries(v,cell,native,early,old,late,scope,branch):
    p,g,y0,visible,y_visible = donor_data(v,cell)
    swap_first = branch=='first_alias'
    h = g if swap_first else p
    label = p if swap_first else g
    accept = ~visible
    if scope!='all': accept &= (v['role_'+cell][4:]==int(scope=='modified'))
    fixed = np.zeros((4,4) if branch=='first_old' else (4,4,4,4))
    matches = []
    matched_pairs = 0
    slots = int(accept.sum())
    denom = slots*(1 if branch=='first_old' else 3)
    for i,x in zip(*np.where(accept)):
        strata = []
        if branch=='first_old':
            vals = old[i,:,x]
            contrasts = vals-(vals.sum(0)-vals)/3
            fixed[p[i]] += contrasts[:,0]
            strata.append((vals[p[i]],np.delete(vals,p[i],0).mean(0)))
        else:
            for donor_group in np.flatnonzero(np.arange(4)!=h[i]):
                eligible = (h==donor_group)
                if branch!='second_all':
                    eligible &= visible[:,x]
                if branch=='second':
                    eligible &= y_visible[:,y0[i,x]]
                donors = np.flatnonzero(eligible)
                if len(donors)<2: continue
                pool = early if swap_first else late
                vals = pool[i,donors,x]
                contrasts = vals-(vals.sum(0)-vals)/(len(vals)-1)
                fixed[h[i],donor_group,label[i],label[donors]] += contrasts[:,0]
                yes = label[donors]==label[i]
                if yes.any():
                    assert yes.sum()==1
                    strata.append((vals[yes][0],vals[~yes].mean(0)))
        if strata:
            matched_pairs += len(strata)
            good,bad = np.mean(strata,axis=0)
            matches.append(np.stack([native[i,x],good,bad]))
    data = np.stack(matches)
    means = data.mean(0)
    result = dict(scope=scope,branch=branch,slots=slots,matched=len(matches),
                  eligible_pairs=denom,paired=matched_pairs,coverage=len(matches)/slots)
    for j,key in enumerate(('native','right','wrong')):
        result[key] = means[j,0]
        result[key+'_nll'] = means[j,1]
        if means[0,0]>0:
            result[key+'_kept'] = means[j,2]/means[0,0]
    result['gain'] = result['right']-result['wrong']
    result['nll_gain'] = result['wrong_nll']-result['right_nll']
    draws = score_perm(fixed)/denom
    assert np.isclose(draws.mean(),0.,atol=1.e-10)
    result.update(fixed_gain=draws[0],permutations=len(draws),null_sd=draws.std(),
                  frac_ge=np.mean(draws>=draws[0]-1.e-10))
    return result,draws


def run(tag,arms,save_as,decompose=False):
    torch.set_num_threads(1)
    src = ROOT/tag
    root = ROOT/'analysis'/save_as
    root.mkdir(parents=True)
    cfg = read(src/'config.json')
    slug = cfg['data']
    strict(['um1217_'+tag,'um1217_inputs_'+slug,'um1217_inputs_ss_reader'],root/'access.json')
    verify('inputs/ss_reader')
    verify('inputs/'+slug)
    m = verify(tag)
    sys.path.insert(0,str(src/'src'))
    from ss_model import build
    assert Path(sys.modules['ss_model'].__file__).resolve()==(src/'src'/'ss_model.py').resolve()
    rows = []
    checks = []
    randomizations = {}
    for rec in m['records']:
        method = rec['mode']
        if method not in arms: continue
        a = src/'train'/rec['name']
        assert sha(a/'final.pt')==rec['sha']
        ck = torch.load(a/'final.pt',map_location='cpu',weights_only=False)
        assert ck['step']==448 and ck['tokens']==57344
        w = rec['w']
        cell = rec['cell']
        base = dict(w=w,mode=method,cell=cell)
        with np.load(ROOT/'inputs'/slug/f'w{w}.npz') as q:
            v = {k:q[k] for k in q.files}
        reader = ck['config']['reader']
        with np.load(ROOT/'inputs/ss_reader'/f'w{reader}.npz') as ref:
            *values,check = recompute(src,v,ref,cell,ck,decompose)
        assert Path(sys.modules['ss_likelihood'].__file__).resolve()==(src/'src'/'ss_likelihood.py').resolve()
        checks.append(dict(**base,**check))
        for scope in ('modified','pass','all'):
            cases = tuple(values[-1]) if decompose else ('first_old','first_alias','second','second_all')
            for branch in cases:
                if decompose:
                    z,perms = summaries(v,cell,*values[:3],values[-1][branch],scope,'second')
                    z['branch'] = branch
                else:
                    z,perms = summaries(v,cell,*values,scope,branch)
                rows.append(dict(**base,**z))
                randomizations[f"{rec['name']}_{scope}_{branch}"] = perms.astype('f4')
        print('reproduced',rec['name'],check,flush=True)
    assert len(checks)==len(arms)*len(set(r['w'] for r in m['records']))*4
    scores = pd.DataFrame(rows)
    scores.to_csv(root/'effects.csv',index=False)
    scores.groupby(['mode','cell','scope','branch']).mean(numeric_only=True).to_csv(root/'means.csv')
    stats = []
    for (mode,cell,scope,branch),group in scores.groupby(['mode','cell','scope','branch']):
        j = dict(mode=mode,cell=cell,scope=scope,branch=branch)
        for key in ['gain','nll_gain','fixed_gain']:
            effects = group[key].to_numpy()
            draws = np.random.default_rng(355711).choice(effects,(20000,len(effects)),replace=True)
            limits = np.quantile(draws.mean(1),[.025,.975])
            stats.append(dict(**j,key=key,delta=effects.mean(),low=limits[0],high=limits[1],
                              worlds=len(effects),wins=int((effects>0).sum()),negative=int((effects<0).sum())))
    pd.DataFrame(stats).to_csv(root/'intervals.csv',index=False)
    pd.DataFrame(checks).to_csv(root/'replay.csv',index=False)
    np.savez_compressed(root/'permutations.npz',**randomizations)
    shutil.copyfile(HERE/'ss_swap.py',root/'ss_swap.py')
    seal(root,dict(tag=tag,hash=sha(src/'manifest.json'),checkpoints=len(checks),arms=arms,
                   supported='post-review steps 448',seed=355711))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('save_as')
    a.add_argument('modes',nargs='+')
    a.add_argument('--decompose',action='store_true')
    opt = a.parse_args()
    run(opt.tag,opt.modes,opt.save_as,opt.decompose)

