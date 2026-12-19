"""Frozen SS3 parent and conditional-function interventions, CPU only.

- The model is the archived cap_cuv_5 head at review (step 448).
- infer() sees only features and opaque names. It forms every source by
  conditional-function pair before exposing any grouping or answer.
- annotate() labels the precomputed alternatives for evaluation, including
  privileged and observable-only controls. No fitting or routing update.
"""
import argparse
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ss3_tasks import BATCH,END,HERE,ROOT,read,save,strict,sha,digest,seal,check_files,verify
from ss_likelihood import normalise,expert

TRANSFER = HERE.parent/'transfer'
if not TRANSFER.is_dir():TRANSFER=HERE
sys.path.insert(0,str(TRANSFER))
from compact import Compact

ARM,CELL = 'cap_cuv_5','c1n1'
SOLVER = 'ss3_parent_swap.py'
MODEL_FILES = ('compact.py','factor.py','metric_write.py','stream_metric.py','product_features.py')
BASE_FILES = ('ss_model.py','gates.py','ss_likelihood.py','ss_group.py','sources.py')
CALIPER = .05


def routes(m,names):
    z = normalise(m.words(names))
    raw = 4*m.bank.router(z).reshape(-1,2,4)
    soft = (2*raw/raw.std(-1,keepdim=True,unbiased=False).clamp_min(2.)).softmax(-1)
    keep = torch.sigmoid(1+2*m.bank.refine(z))
    return soft,keep


def mix(feed,f,keep_mass,change_weight,donor_weight,T):
    """Vary only the argument of T and the identity of the conditional T.

    feed[:,0] is f and the other four entries are old-name predictions.
    For each target keep the *original* bypass f and total revision mass.
    An old/new donor with exactly zero revision mass cannot define a
    conditional mixture. Its placeholder is never given weight by annotate.
    """
    beta = change_weight.sum(-1)
    mass = donor_weight.sum(-1)
    q = donor_weight/torch.where(mass>0,mass,torch.ones_like(mass))[:,None]
    q = torch.where((mass>0)[:,None],q,torch.full_like(q,1./q.shape[-1]))
    weights = torch.cat([change_weight[:,None],beta[:,None,None]*q[None]],dim=1)
    torch.testing.assert_close(weights.sum(-1),beta[:,None].expand_as(weights[:,:,0]),atol=2e-6,rtol=2e-6)
    changed = torch.einsum('nsi,eij->nsej',feed,T)
    revised = torch.einsum('nsej,nke->nskj',changed,weights)
    direct = keep_mass[:,None]*f
    chain = direct[:,None,None]+revised
    assert (chain>=0).all() and torch.isfinite(chain).all()
    torch.testing.assert_close(chain.sum(-1),torch.ones_like(chain[:,:,:,0]),rtol=3e-6,atol=3e-6)
    return chain,mass


@torch.no_grad()
def intervene(m,prefix,name,old_names,new_names):
    """One frozen batch. No task labels, membership, target masks or true parents."""
    assert not m.training and m.arm==ARM and m.smooth==.05
    assert len(old_names)==4 and len(new_names)==16
    k = m.bank
    x = normalise(m.read(prefix))
    prior = m.pred(normalise(x+expert(x,k.w1[:4],k.w2[:4]))).softmax(-1).transpose(0,1)
    p,keep = routes(m,name)
    po,_ = routes(m,old_names)
    pn,kn = routes(m,new_names)
    f = (p[:,0,:,None]*prior).sum(1)
    old = torch.einsum('oe,nej->noj',po[:,0],prior)
    feed = torch.cat([f[:,None],old],dim=1)
    T = m.pred(expert(normalise(m.pred.weight.detach()),k.w1[4:],k.w2[4:]))
    T = (T/T.std(-1,keepdim=True,unbiased=False).clamp_min(1.)).softmax(-1)
    stay = (p[:,1]*keep).sum(-1)
    weight = p[:,1]*(1-keep)
    donor = pn[:,1]*(1-kn)
    chain,donor_beta = mix(feed,f,stay,weight,donor,T)
    base = chain.clamp_min(1e-10).log()
    u = F.normalize(m.words(name)[:,:32],dim=1)
    v = F.normalize(prefix[:,:16],dim=1)
    feature = (u[:,:,None]*v[:,None,:]).flatten(1)
    corr = (feature@m.private)@F.normalize(m.pred.weight[:,:16],dim=1).T
    final = ((1-m.smooth)*base.exp()+m.smooth/16).log()+corr[:,None,None]

    # The unchanged column must agree with the original implementation, not
    # just with another use of this reimplementation.
    ref = m(prefix,name)
    err = {}
    for key,value in [('coarse',base[:,0,0]),('logits',final[:,0,0]),
                      ('soft_routes',p.flatten(1)),('direct',stay)]:
        torch.testing.assert_close(value,ref[key],atol=3e-5,rtol=1e-5)
        err[key]=float((value-ref[key]).abs().max())
    # Swapping an alias with its own condition is another no-op for all five
    # candidate feeds, including after the hidden correction.
    idx = (new_names[None,:]==name[:,None]).long()
    assert (idx.sum(1)==1).all()
    own = idx.argmax(-1)+1
    pos = torch.arange(len(name))
    for y in (base,final):
        torch.testing.assert_close(y[pos,:,own],y[:,:,0],atol=3e-5,rtol=1e-5)
    cosine = F.normalize(p[:,0],dim=1)@F.normalize(po[:,0],dim=1).T
    return dict(base=base.log_softmax(-1),final=final.log_softmax(-1),feed=feed,
                beta=weight.sum(1),route=p.flatten(1),cosine=cosine,corr=corr,
                donor_beta=donor_beta,stay=stay),err


@torch.no_grad()
def infer(m,prefix,names,old,new,batch_size=512):
    assert len(prefix)==len(names) and prefix.device.type=='cpu'
    assert torch.unique(torch.cat([old,new])).numel()==20
    first = {}
    errors = {}
    for u,z in zip(prefix.split(batch_size),names.split(batch_size),strict=True):
        values,err = intervene(m,u,z,old,new)
        beta = values.pop('donor_beta')
        for key,value in values.items():first.setdefault(key,[]).append(value.numpy())
        for key,e in err.items():errors[key]=max(errors.get(key,0.),e)
    out = {k:np.concatenate(parts) for k,parts in first.items()}
    out['donor_beta'] = beta.numpy()
    return out,errors


def normal_weights(mask):
    return mask.astype('f8')/np.maximum(1,mask.sum(1,keepdims=True))


def primary_weights(feed,cosine,same_parent):
    """No final answer is used. Privileged p appears only at scoring."""
    old = feed[:,1:].astype('f8')
    assert same_parent.shape==cosine.shape==old.shape[:2]
    assert (same_parent.sum(1)==1).all()
    wrong = ~same_parent
    peak = old.max(2)
    entropy = -(old*np.log(np.maximum(old,1e-30))).sum(2)/np.log(16.)
    matches = wrong.copy()
    for stat in (peak,entropy):
        matches &= np.abs(stat-stat[same_parent][:,None])<=CALIPER
    close = cosine>=cosine.max(1,keepdims=True)-1.e-7
    native = np.zeros((len(old),5))
    native[:,0] = 1
    def donors(mask):
        return np.column_stack([np.zeros(len(old)),normal_weights(mask)])
    all_sources = dict(self=native,same=donors(same_parent),wrong=donors(wrong),
                       random=donors(np.ones_like(wrong)),route=donors(close))
    eligible = matches.any(1)
    subset = dict(self=native*eligible[:,None],same=all_sources['same']*eligible[:,None],
                  wrong=donors(matches))
    return all_sources,subset,matches


def secondary_weights(p,g,donor_p,donor_g,eligible):
    """Average within each other donor parent before averaging across them."""
    n = len(p)
    same = np.zeros((n,16))
    wrong = np.zeros_like(same)
    which = np.zeros((n,4),bool)
    for parent in range(4):
        group = eligible&(p!=parent)[:,None]&(donor_p==parent)[None,:]
        a = group&(donor_g[None,:]==g[:,None])
        b = group&(donor_g[None,:]!=g[:,None])
        both = a.any(1)&b.any(1)
        same += normal_weights(a)*both[:,None]
        wrong += normal_weights(b)*both[:,None]
        which[:,parent]=both
    count = which.sum(1)
    self_weight = np.zeros((n,17))
    self_weight[:,0] = count>0
    def donor(values):
        return np.column_stack([np.zeros(n),values/np.maximum(1,count[:,None])])
    out = dict(self=self_weight,same=donor(same),wrong=donor(wrong))
    for value in out.values():
        np.testing.assert_allclose(value.sum(1),(count>0).astype(float),atol=1.e-9)
    for parent in range(4):
        np.testing.assert_allclose(same[:,donor_p==parent].sum(1),wrong[:,donor_p==parent].sum(1))
    return out,count


def check_saved(arrays,stored,indices,y,z):
    """CPU vs archived review predictions. Allow measured near-ties only."""
    replay = {}
    for key,logp,label in [('coarse_',np.log(np.maximum(1.e-10,arrays['feed'][:,0])),z),
                           ('base_',arrays['base'][:,0,0],y),('',arrays['final'][:,0,0],y)]:
        pred = logp.argmax(1)
        target = stored[key+'pred'][indices]
        diff = pred!=target
        gap = logp.max(1)-logp[np.arange(len(logp)),target]
        nll = -logp[np.arange(len(logp)),label]
        dev = float(np.abs(nll-stored[key+'nll'][indices]).max())
        assert dev<=3.e-4 and gap.max()<=5.e-5 and diff.mean()<=.001,(key,dev,gap.max(),diff.sum())
        replay[key+'max_nll_error'] = dev
        replay[key+'ties'] = int(diff.sum())
    for k,v in [('soft_routes',arrays['route']),('direct',arrays['stay'])]:
        err = float(np.abs(v-stored[k][indices]).max())
        assert err<=5.5e-4,(k,err)
        replay[k+'_error'] = err
    return replay



def annotate(arrays,stored,v,indices,old_names,new_names,w,save_at=None):
    """Attach diagnostic labels to a completed prediction tensor; never a model call."""
    alias = v['test_plan'][indices]
    x = v['test_raw'][indices]
    p = v['p'][alias-4]
    z = v['bases'][p,x]
    y = v[CELL][alias,x]
    checks = check_saved(arrays,stored,indices,y,z)
    use = v['target'][alias-4]&~v['allowed'][alias-4,x]
    assert use.sum()==512
    alias,x,p,z,y = [a[use] for a in (alias,x,p,z,y)]
    g = v['g'][alias-4]
    to_plan = np.argsort(v['names'])
    old_p = to_plan[old_names]
    novel = to_plan[new_names]-4
    assert set(old_p)==set(range(4)) and set(novel)==set(range(16))
    dp,dg = v['p'][novel],v['g'][novel]
    donor_z = v['bases'][old_p[None,:],x[:,None]]
    # This is a *post hoc* demonstration-coverage check. The donor would
    # receive z at x' satisfying P_{donor}(x')=z. Do not inspect donor output.
    query = np.argsort(v['bases'],axis=1)[dp[None,:],z[:,None]]
    seen = v['allowed'][novel[None,:],query]
    valid = np.broadcast_to(arrays['donor_beta'][None,:]>0,seen.shape)
    feed,cos,beta = (arrays[k][use] for k in ('feed','cosine','beta'))
    old_ok = old_p[None,:]==p[:,None]
    available,calibrated,matches = primary_weights(feed,cos,old_ok)
    second,coverage = secondary_weights(p,g,dp,dg,valid)
    subset,both = secondary_weights(p,g,dp,dg,valid&seen)
    origin = np.zeros((len(x),17))
    origin[:,0] = 1.
    eligible_sources = {k:available[k] for k in ('self','same','wrong')}
    scopes = [
        ('first',available,dict(self=origin),np.ones(len(x))),
        ('matched',calibrated,dict(self=origin),matches.sum(1)),
        ('cross',eligible_sources,second,coverage),
        ('cross_seen',eligible_sources,subset,both),
    ]
    post = {}
    for kind in ('base','final'):
        logp = arrays[kind][use]
        pred = logp.argmax(-1)
        post[kind+'_pred'] = pred.astype('u1')
        post[kind+'_nll'] = -np.take_along_axis(logp,y[:,None,None,None],axis=3)[...,0]
    if save_at is not None:
        np.savez_compressed(save_at,index=indices[use],alias=alias,x=x,z=z,y=y,old=old_names,new=new_names,
                            p=p,g=g,old_p=old_p,donor_p=dp,donor_g=dg,donor_z=donor_z,matched=matches,
                            feed=feed,beta=beta,cosine=cos,route=arrays['route'][use],correction=arrays['corr'][use],
                            donor_beta=arrays['donor_beta'],seen=seen,coverage=coverage,coverage_seen=both,**post)
    effects = np.stack([(post['base_pred']==y[:,None,None]).astype('f8'),post['base_nll'],
                        (post['final_pred']==y[:,None,None]).astype('f8'),post['final_nll']],axis=-1)
    rows = []
    for scope,families,transforms,num in scopes:
        for source,a in families.items():
            for condition,b in transforms.items():
                ok = (a.sum(1)>0)&(b.sum(1)>0)
                effect = np.einsum('ns,nk,nskd->nd',a,b,effects,optimize=True)
                hits = (a[:,1:]*old_ok).sum(1)
                collision = (a[:,1:]*(~old_ok)*(donor_z==z[:,None])).sum(1)
                correct_z = (a*(feed.argmax(-1)==z[:,None])).sum(1)
                for group,criterion in [('change',y!=z),('retain',y==z),('all',np.ones(len(x),bool))]:
                    keep = ok&criterion
                    base_right,base_nll,right,nll = effect[keep].sum(0)
                    rows.append(dict(w=w,family=w//10,group=group,scope=scope,source=source,
                                     condition=condition,n=int(keep.sum()),total=int(criterion.sum()),
                                     correct=right,nll_sum=nll,base_correct=base_right,base_nll_sum=base_nll,
                                     parent_hit=hits[keep].sum(),given_z_correct=correct_z[keep].sum(),
                                     same_colour_wrong=collision[keep].sum(),beta_sum=beta[keep].sum(),
                                     beta_zero=int((beta[keep]==0).sum()),paired_sum=int(num[keep].sum())))
    checks.update(w=w,n_swapped=len(x),n_history_checked=len(indices),zero_donors=int((~valid[0]).sum()))
    return rows,checks


def run_one(root,record,src,item,out):
    w = record['w']
    d = root/'train'/record['name']
    assert record['mode']==ARM and record['cell']==CELL and record['w']==item['w']
    assert sha(d/'final.pt')==record['sha']
    cp = torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    cfg = cp['config']
    assert cp['step']==cp['data_cursor']==END==448 and cp['tokens']==END*BATCH
    assert cfg['mode']==ARM and cfg['cell']==CELL and cfg['data']==src
    assert cfg['reader']==item['lector'] and cfg['stream']==item['train']
    assert cfg['w']==w and cfg['parent']==sha(ROOT/'inputs'/src/'manifest.json')
    assert cfg['target']==item['targets'][CELL]
    m = Compact(ARM)
    m.load_state_dict(cp['model'],strict=True)
    m.eval()
    m.requires_grad_(False)
    assert sum(t.numel() for t in m.parameters())==74752
    data_path = ROOT/'inputs'/src/f'w{w}.npz'
    with np.load(data_path) as v:
        # Exposure counts distinguish the original four aliases. This requires
        # no father, function, target-name or missing-answer information.
        train_names = v['names'][v['train_plan']]
        names,count = np.unique(train_names,return_counts=True)
        old,new = names[count>192],names[count==192]
        labels = v['names'][v['test_plan']]
        test_rows = v['test_rows']
        assert digest(test_rows,labels)==item['test']
        pos = np.flatnonzero(np.isin(labels,new))
        assert len(pos)==8192 and len(old)==4 and len(new)==16
        with np.load(ROOT/'inputs/ss_reader'/f"w{item['lector']}.npz") as raw:
            prefix = torch.from_numpy(raw['test'][test_rows[pos]])
        arrays,err = infer(m,prefix,torch.from_numpy(labels[pos]).long(),
                           torch.from_numpy(old).long(),torch.from_numpy(new).long())
        rows,checks = annotate(arrays,cp['outputs']['review'],v,pos,old,new,w,out/f'w{w}.npz')
    return rows,dict(**checks,**err,checkpoint=record['sha'])


KEYS = ['group','scope','source','condition']


def summarize(rows):
    t = pd.DataFrame(rows)
    agg = t.drop(columns=['w']).groupby(['family',*KEYS],as_index=False).sum(numeric_only=True)
    n = agg.n.replace(0,np.nan)
    agg['coverage'] = agg.n/agg.total.replace(0,np.nan)
    for num,col in [('correct','accuracy'),('nll_sum','nll'),('base_correct','base_accuracy'),
                    ('base_nll_sum','base_nll'),('given_z_correct','transmitted_accuracy'),
                    ('beta_sum','beta'),('paired_sum','eligible_per_case')]:
        agg[col] = agg[num]/n
    agg['source_p_hit'] = np.where(agg.source=='self',np.nan,agg.parent_hit/n)
    agg['wrong_old_collision'] = agg.same_colour_wrong/(agg.n-agg.parent_hit).replace(0,np.nan)
    agg.loc[agg.source=='self','wrong_old_collision']=np.nan
    fields = ['accuracy','base_accuracy','nll','base_nll','coverage','beta','source_p_hit',
              'transmitted_accuracy','eligible_per_case','wrong_old_collision']
    summary = agg.groupby(KEYS)[fields].mean()
    summary['valid_families'] = agg.groupby(KEYS).accuracy.count()
    return t,agg,summary


def contrasts(agg):
    """An exploratory reference only: family-paired effects, not independent queries."""
    pairings = [
        ('first','self','self','wrong','self'),('first','same','self','wrong','self'),
        ('first','same','self','self','self'),('first','route','self','random','self'),
        ('matched','same','self','wrong','self'),
    ]
    for key in ('cross','cross_seen'):
        for a in ('self','same','wrong'):
            pairings.extend([(key,a,'same',a,'wrong'),(key,a,'self',a,'wrong'),(key,a,'self',a,'same')])
    records = []
    for group,block in agg.groupby('group'):
        data = block.set_index(['scope','source','condition','family']).sort_index()
        for scope,i,j,k,l in pairings:
            left,right = data.loc[scope,i,j],data.loc[scope,k,l]
            assert (left.n==right.n).all() and left.index.equals(right.index)
            for score in ('accuracy','base_accuracy','nll','base_nll'):
                values = (left[score]-right[score]).dropna().to_numpy()
                if len(values):
                    index = np.random.default_rng(7381).integers(len(values),size=(20000,len(values)))
                    average = float(values.mean())
                    lo,hi = np.percentile(values[index].mean(1),[2.5,97.5])
                else:average=lo=hi=np.nan
                records.append(dict(group=group,scope=scope,left=i+'-'+j,right=k+'-'+l,score=score,
                                    n=int(left.n.sum()),total=int(left.total.sum()),families=len(values),
                                    delta=average,lo=lo,hi=hi,positive=int((values>0).sum())))
    return pd.DataFrame(records)


def main(tag,name):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert not torch.cuda.is_initialized() and name.isidentifier() and tag.isidentifier()
    root = ROOT/tag
    out = ROOT/'analysis'/name
    out.mkdir(parents=True)
    spec = read(root/'config.json')
    src = spec['data']
    assert src in ('ss_d3','ss_v3')
    strict(['um1217_'+tag,'um1217_inputs_'+src,'um1217_inputs_ss_reader'],out/'access.json')
    data = verify('inputs/'+src)
    model_data = verify(tag)
    verify('inputs/ss_reader')
    assert spec['digest']==sha(ROOT/'inputs'/src/'manifest.json')
    assert model_data['families']==data['families']==spec['families']
    for folder,files in ((TRANSFER,MODEL_FILES),(HERE,BASE_FILES)):
        for fn in files:
            assert sha(folder/fn)==spec['source'][fn]==model_data['files']['src/'+fn],fn
    index = {r['w']:r for r in data['records']}
    keep = [r for r in model_data['records'] if r['cell']==CELL and r['mode']==ARM]
    assert len(keep)==len(index) and set(index)=={r['w'] for r in keep}
    rows,errors = [],[]
    for record in keep:
        batch,info = run_one(root,record,src,index[record['w']],out)
        rows.extend(batch)
        errors.append(info)
        print('verified',record['w'],info['n_swapped'],info['max_nll_error'],info['ties'],flush=True)
    raw,family,summary = summarize(rows)
    expected = 32*sum(v['audit']['held_modified'] for v in data['records'])
    primary = raw[(raw.group=='change')&(raw.scope=='first')]
    assert (primary.groupby('source').n.sum()==expected).all()
    raw.to_csv(out/'worlds.csv',index=False)
    family.to_csv(out/'families.csv',index=False)
    summary.to_csv(out/'summary.csv')
    contrasts(family).to_csv(out/'paired.csv',index=False)
    save(out/'replay.json',errors)
    shutil.copyfile(HERE/SOLVER,out/SOLVER)
    assert not torch.cuda.is_initialized()
    seal(out,dict(data=src,models=tag,arm=ARM,cell=CELL,step=END,worlds=len(keep),
                  model_manifest=sha(root/'manifest.json'),data_manifest=spec['digest'],
                  reader=sha(ROOT/'inputs/ss_reader/manifest.json'),changed=expected,
                  first='intervene only on the revised input. Direct branch, second route and correction fixed',
                  cross='condition transfers preserve total revision probability and the original bypass',
                  matched='wrong source within .05 max probability and .05 normalized entropy of true source',
                  cross_seen='pair by common donor parent, both functions demonstrated on that latent input',
                  random='mean of outcomes across four old aliases, not the outcome of a mean prediction',
                  uncertainty='exploratory paired family bootstrap, 20000 draws, seed 7381, unadjusted'))
    check_files(out,read(out/'manifest.json')['files'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('name')
    opt = cli.parse_args()
    main(opt.tag,opt.name)

