"""Audit actual training streams. The witness uses visible names, U53 inputs and answers only."""
import argparse
import shutil

from ss3_tasks import *


def available(features,names,labels,W):
    """Infer the rule language from the warm and mixed demonstrations."""
    x = (features@W.T).argmax(-1)-55
    assert x.min()>=0 and x.max()<16
    order,n = np.unique(names,return_counts=True)
    phrase = np.r_[order[n>192],order[n==192]]
    assert len(order[n>192])==4 and len(order[n==192])==16
    counts = np.zeros((20,16,16),int)
    np.add.at(counts,(np.argsort(phrase)[names],x,labels),1)
    # At least nine of sixteen repeats for a novel item. Only a rejection
    # check on observation noise, not a label precomputed for the learner.
    count = counts.max(2)
    obs = np.where(count>=9,counts.argmax(2),-1)
    assert (obs[:4]>=0).all() and ((obs[4:]>=0).sum(1)==12).all()
    return phrase,obs,int(len(names)-np.where(count>=9,count,0).sum())


def infer(obs):
    """Can every supported grouping agree, without being given a parent?

    Test the explicit shared-function hypothesis. For each candidate old
    map align any observed novel row x -> y as old(x) -> y. Four compatible
    novel rows must cover the 16 arguments, agree on every overlap, use
    distinct old parents, and be compatible with the specified number of
    fixed points. A broken positive contract fails instead of filling holes
    with a guess from the true labels.
    """
    old,new = obs[:4],obs[4:]
    assert (np.sort(old,1)==np.arange(16)).all()
    maps = np.stack([new[:,np.argsort(t)] for t in old])
    fixed = (maps==np.arange(16)).sum(2)
    support = np.zeros((16,16,16),bool)
    parents = np.zeros((16,4),bool)
    all_fits = 0
    def search(level,group,rule,count):
        nonlocal all_fits
        if level==4:
            if count.min()<2 or (rule==np.arange(16)).sum()!=KEPT:return
            all_fits+=1
            for k,row in enumerate(group):
                parents[row,k] = True
                support[row,np.arange(16),rule[old[k]]]=True
            return
        # Every visible argument contributes either a demonstrated change or
        # a fixed point. Four omitted cases provide at most four more matches.
        for i in np.flatnonzero((fixed[level]<=KEPT)&(fixed[level]>=KEPT-4)):
            if i in group:continue
            trial = maps[level,i]
            shared = (trial>=0)&(rule>=0)
            if np.any(rule[shared]!=trial[shared]):continue
            search(level+1,group+[i],np.where(trial>=0,trial,rule),count+(trial>=0))
    search(0,[],np.full(16,-1),np.zeros(16,int))
    prediction = np.where(support.sum(2)==1,support.argmax(2),-1)
    match = np.sum(old[:,None,:]==new[None,:,:],axis=2).T
    return prediction,dict(feasible_groups=all_fits,unique_parent=int((parents.sum(1)==1).sum())),match


def inspect(tag):
    import torch
    torch.set_num_threads(1)
    dest = ROOT/'certificates'/tag
    dest.mkdir(parents=True)
    strict(['um1217_inputs_ss_reader','um1217_inputs_'+tag,'um1217_u53'],dest/'access.json')
    reader = verify('inputs/ss_reader')
    m = verify('inputs/'+tag)
    assert m['kind']==KIND
    records = []
    for family in m['families']:
        items = [q for q in m['records'] if q['family']==family]
        assert len(items)==4
        worlds = []
        for q in items:
            with np.load(ROOT/'inputs'/tag/f"w{q['w']}.npz") as f:
                worlds.append({k:f[k] for k in f.files})
        checked = audit_family(worlds)
        assert checked==[q['audit'] for q in items]
        with np.load(ROOT/'inputs/ss_reader'/f"w{items[0]['lector']}.npz") as data:
            schedule = schedule3(family,worlds[0],data['raw'],data['held'])
            actual_features = data['train'][schedule['train_rows']]
        record, = [q for q in reader['records'] if q['world']==items[0]['lector']]
        assert sha(record['checkpoint'])==record['sha']
        W = torch.load(record['checkpoint'],map_location='cpu',weights_only=False)['model']['lm_head.weight'].float().numpy()
        for entry,v in zip(items,worlds):
            assert all((v[k]==val).all() for k,val in schedule.items())
            w = entry['w']
            plan = v['train_plan']
            raw = v['train_raw']
            names = v['names'][plan]
            held = v['target'][:,None]&~v['allowed']
            change = held&v['role_c1n1'][4:].astype(bool)
            assert digest(v['train_rows'],names)==entry['train']
            for cell in CELLS:
                labels = v[cell][plan,raw]
                assert digest(labels)==entry['targets'][cell]
                stable,visible,disagreement = available(actual_features,names,labels,W)
                decoded,meta,matches = infer(visible)
                # Scoring starts here. Hidden labels never enter the solver.
                key = np.argsort(v['names'])[stable]
                assert (key[:4]<4).all() and (key[4:]>=4).all()
                obs = visible[np.argsort(key)]
                assert (obs[:4]==v[cell][:4]).all()
                assert (obs[4:]==np.where(v['allowed'],v[cell][4:],-1)).all()
                idx = np.argsort(key[4:])
                decode = decoded[idx]
                exact = (decode==v[cell][4:])
                holes = ~v['allowed']
                if cell=='c1n1':
                    assert exact[holes].all()
                agreement = matches[idx][:,np.argsort(key[:4])]
                top = agreement==agreement.max(1,keepdims=True)
                copy = (top==1)[:,:,None]&(v[cell][:4][None,:,:]==v[cell][4:,None,:])
                direct = copy.sum(1)/top.sum(1,keepdims=True)
                score = dict(family=family,w=w,cell=cell,**meta,reader_disagreements=disagreement,
                             correct_all=int(exact[holes].sum()),queries=64,
                             target_modified=int(change.sum()),correct_modified=int(exact[change].sum()),
                             target=int(held.sum()),correct_targets=int(exact[held].sum()),
                             rejected=int(((decode<0)&held).sum()),
                             same_row_old_expected=float(direct[held].mean()),
                             same_row_modify_sum=float(direct[change].sum()),
                             marginal_shortcut_valid=entry['audit']['old_row_shortcut_valid'],
                             min_demonstrations=entry['audit']['donor_min'])
                records.append(score)
                np.savez(dest/f'w{w}_{cell}.npz',visible=visible,opaque=stable,
                         predicted=decoded,matches=matches)
            print('demonstrations',w,records[-1]['correct_targets'],records[-1]['target_modified'],
                  records[-1]['reader_disagreements'],flush=True)
    save(dest/'report.json',records)
    shutil.copyfile(HERE/'ss3_audit.py',dest/'ss3_audit.py')
    seal(dest,dict(tag=tag,kind=KIND,dataset=sha(ROOT/'inputs'/tag/'manifest.json'),
                   worlds=len(m['records']),positive='observations-only, old + shared-composition witness',
                   negative='each changed held private target independently permits 15 outcomes'))


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    opt = a.parse_args()
    inspect(opt.tag)

