"""Confirmatory S57 and S59 contrasts using whole-world pairs and a reproduced two-epoch stream."""
import csv, hashlib, json, sys, shutil
from pathlib import Path
import numpy as np
from util import ROOT,HERE,sha,save,seal
from real_results import verify,dump

WORLDS=tuple(range(121,137))
DRAWS=20000
SEED=161216


def load_scores(stage):
    p=ROOT/(stage+'_nested_eval_results')
    evidence=verify(p)
    cfg=json.load(open(HERE/'recipes'/(stage+'.json')))
    assert sha(HERE/'recipes'/(stage+'.json'))==sha(p/(stage+'.json'))
    assert tuple(cfg['worlds'])==tuple(evidence['worlds'])==WORLDS
    assert evidence['split']=='eval' and evidence['condition']=='nested'
    a=sum(cfg['queues'],[])
    assert len(a)==len(set(a))
    lines=list(csv.DictReader(open(p/'worlds.csv')))
    assert len(lines)==len(a)*16
    rows={(a.index(r['arm']),int(r['world'])):r for r in lines}
    out={}
    for i in range(len(a)):
        batch=[rows[i,w] for w in WORLDS]
        for w,r in zip(WORLDS,batch):
            assert int(r['seed'])==2000+w and int(r['tail_total'])==3072
            assert int(r['specific_pairs'])==768 and int(r['shared_pairs'])==2304
            assert int(r['head_specific_pairs'])==256
            primary=all(float(r[k])>=v for k,v in [('regular',.99),('head',.95),('tail',.90),
                         ('specific',.80),('head_specific',.90)])
            assert int(r['pass_nested'])==primary
            if r.get('assignment'):
                good=primary and float(r['swap_child'])>=.8 and float(r['no_child'])>=.9
                assert good==int(r['pass_nested_switch'])
        for k in ('regular','head','tail','shared','specific','head_specific','head_shared',
                 'swap_child','no_child','assignment','move','flat','nll','tail_nll','seconds',
                 'pass_nested','pass_nested_switch','same_answer','change_orig','dev_tail_512','dev_tail_1024'):
            if batch[0].get(k):
                out[i,k]=np.array([float(r[k]) for r in batch])
                assert np.isfinite(out[i,k]).all()
    return out,a,sha(p/'manifest.json')


def boot_counts(seed=SEED,draws=DRAWS):
    rng=np.random.default_rng(seed)
    return rng.multinomial(len(WORLDS),np.full(16,1./16),size=draws).astype('float64')/16.


def paired(d,weights):
    assert np.isfinite(d).all() and d.shape==(16,)
    lo,hi=np.quantile(weights@d,[.025,.975])
    return dict(delta=d.mean(),lo=lo,hi=hi,positive=int((d>0).sum()),negative=int((d<0).sum()),
                tie=int((d==0).sum()),wins=int(lo>0 and (d>0).sum()>=10),diff=json.dumps(d.tolist()))


def one_world(w,refs,partial=False):
    import torch
    from transfer import create
    from select_updates import audit_changes
    data=ROOT/f'corpus_alias_nested{w}'
    master=ROOT/f's58_nested{w}'/f's{2000+w}_{refs["s58"][0]}'
    c=json.load(open(master/'config.json'))
    s=json.load(open(master/'metrics.json'))
    assert c['seed']==w+2000 and c['data_seed']==700000+c['seed']
    assert sha(master/'final.pt')==s['checkpoint']['sha256']
    before=torch.load(master/'final.pt',map_location='cpu',weights_only=False)['model']
    src=np.load(data/'train.npy',mmap_mode='r')
    rng=np.random.default_rng(c['data_seed'])
    first,second=[src[rng.permutation(len(src))] for _ in range(2)]
    digest=lambda t:hashlib.sha256(t.tobytes()).hexdigest()
    streams={'s58':digest(first),'s59':digest(second),'s57':digest(np.concatenate([first,second]))}
    lineage={};seen=[]
    assert refs['s57'][13]==refs['s58'][0]
    for tag,arms in refs.items():
        path=ROOT/f'{tag}_nested{w}'
        for j,arm in enumerate(arms):
            row=path/f's{2000+w}_{arm}'
            if partial and not (row/'metrics.json').exists():continue
            p=json.load(open(row/'config.json'))
            met=json.load(open(row/'metrics.json'))
            assert p['data_seed']==c['data_seed'] and p['seed']==c['seed']
            assert p['dataset_sha256']==c['dataset_sha256']==sha(data/'manifest.json')
            assert met['stream_sha256']==streams[tag] and met['model']['arm']==arm
            assert p['epochs']==(2 if tag=='s57' else 1)
            if tag!='s59':
                assert met['trunk_sha256']==s['trunk_sha256']
                continue
            info=met['prefix']
            assert info['stream']==streams['s58'] and info['initial']==s['trunk_sha256']
            assert p['skip_epochs']==1 and info['cumulative_budget']==4587520
            assert met['params']==547895 and p['parent_file']==s['checkpoint']['sha256']
            parent=ROOT/p['parent_release']
            assert info['source']==parent.name and info['phase']==p['phase']
            assert p['parent_digest']==sha(parent/'manifest.json') and sha(parent/'final.pt')==p['parent_file']
            assert sha(row/'final.pt')==met['checkpoint']['sha256']
            model=create(**p['arch'])
            state=torch.load(row/'final.pt',map_location='cpu',weights_only=False)['model']
            model.load_state_dict(state,strict=True)
            assert model.phase==p['phase'] and model.extension is None
            if model.phase!='reset':
                change=audit_changes(model,before,model.phase)
            else:
                assert all(x.requires_grad and torch.isfinite(x).all() for x in model.parameters())
                assert state.keys()==before.keys()
                change=dict(phase='reset',trainable_numel=sum(x.numel() for x in model.parameters()),
                            frozen_numel=0,parameters={k:dict(abs_change=float((v-before[k]).float().norm()))
                                                        for k,v in state.items()})
            assert any(x['abs_change']>0 for x in change['parameters'].values())
            assert change['trainable_numel']==info['trainable']
            assert change['frozen_numel']+info['trainable']==met['params']
            lineage[j]=change
            seen.append(dict(id=j,world=w,trainable=info['trainable'],phase=p['phase'],
                      seconds1=s['train_seconds'],seconds2=met['train_seconds'],
                      seconds_total=s['train_seconds']+met['train_seconds'],trunk=s['trunk_sha256'],
                      parent=p['parent_file'],checkpoint=met['checkpoint']['sha256'],**streams))
    return lineage,seen


def contrast(left,right,i,j,values,weights):
    rows=[]
    for (ix,k),u in values[left].items():
        if i!=ix or (j,k) not in values[right]:continue
        v=values[right][j,k]
        rows.append(dict(left=left,i=i,right=right,j=j,key=k,mean_left=u.mean(),mean_right=v.mean(),
                         **paired(u-v,weights)))
    s={r['key']:r for r in rows}
    return rows,dict(i=i,j=j,right=right,stable=int(values[left][i,'pass_nested_switch'].sum()),
           specific_up=s['specific']['wins'],
           prediction_win=int(s['specific']['wins'] and min(s[k]['delta'] for k in ('regular','shared'))>=-.01),
           noninferior=int(s['specific']['lo']>=-.02 and min(s[k]['lo'] for k in ('regular','shared'))>=-.01))


def run(tag):
    stages=['s57'] if tag=='s57' else ['s57','s58','s59']
    assert tag in ('s57','s59')
    values={};refs={};evid={}
    for k in stages:values[k],refs[k],evid[k]=load_scores(k)
    home=ROOT/(tag+'_confirm16')
    home.mkdir(exist_ok=True)
    assert not (home/'manifest.json').exists()
    start=dict(tag=tag,input=evid,code=sha(__file__))
    if (home/'start.json').exists():assert json.load(open(home/'start.json'))==start
    else:save(home/'start.json',start)
    if tag=='s59':
        audit=[]
        for w in WORLDS:
            detail,summary=one_world(w,refs)
            assert len(detail)==len(refs['s59'])
            save(home/('freeze_'+str(w)+'.json'),detail)
            audit.extend(summary)
            print('verified updates',w,flush=True)
        dump(home/'training.csv',audit)
        assert len({r['trunk'] for r in audit})==16
    weights=boot_counts()
    rows=[];checks=[]
    for k in stages:
        for j in range(len(refs[k])):
            if k==tag and not j:continue
            r,c=contrast(tag,k,0,j,values,weights)
            rows.extend(r);checks.append(c)
    dump(home/'pairs.csv',rows);dump(home/'criteria.csv',checks)
    shutil.copy(__file__,home)
    win=sum(v['prediction_win'] for v in checks)
    print(tag,'stable',checks[0]['stable'],'wins',win,'/',len(checks))
    seal(home,dict(stage=tag,units='16 independent worlds',draws=DRAWS,seed=SEED,inputs=evid))

if __name__=='__main__':run(sys.argv[1])

