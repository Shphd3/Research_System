"""Verify conditional-only second phases and separate necessity after fitting from re-training."""
from util import *
from stage_audit import recheck
from alias_audit import panel,rate,restore,datasets,verify,dump,basic,counterfactual,evaluate
from select_updates import PHASES,audit_changes
from work_budget import main_cost
import torch,sys

def crossed(st,old,which):
    assert st.keys()==old.keys()
    # Deliberately independent from the selection code used to train each model.
    Q={'query_q','query_k','operator_both.weight','operator_both.bias'}
    B={'operator_a'}
    assert Q|B<=set(st)
    assert all(torch.equal(v,old[k]) for k,v in st.items() if k not in Q|B)
    keep=dict(parent=set(),both=B|Q,newQ=Q,newB=B)[which]
    return {k:(v if k in keep else old[k]) for k,v in st.items()}

def one(stage,w,mini=False):
    if not mini:recheck(stage,w)
    work=ROOT/f'{stage}_nested{w}'
    dest=ROOT/(work.name+('_dev_partial' if mini else '_dev_tune'))
    if (dest/'manifest.json').is_file():verify(dest);return
    a=json.load(open(HERE/'recipes'/(stage+'.json')))
    names=sum(a['queues'],[])
    data=ROOT/f'corpus_alias_nested{w}'
    plan=datasets(data.name,'dev','cuda')
    panel_all=panel(plan,json.load(open(data/'truth.json')),'nested')
    if mini:
        plan=tuple(v[:192] if v is not None else None for v in plan)
        panel_all={k:v[:192] for k,v in panel_all.items()}
    dest.mkdir(exist_ok=True)
    link=dict(dataset=sha(data/'manifest.json'),version=sha(__file__),
              stage=stage,world=w,partial=mini,receipt=sha(work/'manifest.json'))
    if not mini:link['predictions']=sha(ROOT/(work.name+'_dev_child')/'manifest.json')
    if (dest/'start.json').exists():assert json.load(open(dest/'start.json'))==link
    else:save(dest/'start.json',link)
    shutil.copy(__file__,dest);shutil.copy(HERE/'select_updates.py',dest)
    tables=[]; audit=[]
    for i,arm in enumerate(names):
        path=work/f's{2000+w}_{arm}'
        c=json.load(open(path/'config.json'))
        info=json.load(open(path/'metrics.json'))
        model=restore(path)
        assert model.phase==PHASES[i] and model.extension is None
        model.cpu()
        parent=ROOT/c['parent_release']
        parent_state=torch.load(parent/'final.pt',weights_only=False,map_location='cpu')['model']
        actual=torch.load(path/'final.pt',weights_only=False,map_location='cpu')['model']
        assert all(torch.equal(actual[k],v) for k,v in model.state_dict().items())
        changes=audit_changes(model,parent_state,model.phase)
        assert any(v['abs_change']>0 for v in changes['parameters'].values())
        assert info['prefix']['trainable']==changes['trainable_numel']
        assert changes['trainable_numel']+changes['frozen_numel']==info['params']==547895
        save(dest/f'{i}_updates.json',changes)
        audit.append(dict(id=i,world=w,phase=model.phase,trainable=changes['trainable_numel'],
                    unchanged=sum(e['abs_change']==0 for e in changes['parameters'].values())))
        if i: continue
        model.cuda()
        for which in ['both','parent','newQ','newB']:
            p=dest/(which+'.npz')
            model.load_state_dict(crossed(actual,parent_state,which))
            model.eval()
            evaluate(model,plan,64,output=p)
            model.eval()
            z=dict(np.load(p))
            if which in ('both','parent'):
                src=path if which=='both' else parent
                old=np.load(src/'dev.npz')
                assert np.array_equal(old['pred'][:len(z['pred'])],z['pred'])
            if not mini:
                fields=basic(z,panel_all,'nested')
                fields['head_specific']=rate(z['pred'],panel_all['answer'],
                                        (panel_all['mask']==1)&panel_all['special'])
                if which=='both':
                    f,stats=counterfactual(model,plan,panel_all,z)
                    np.savez_compressed(dest/'switch.npz',**f)
                    fields.update(stats)
                tables.append(dict(world=w,arm=arm,kept=which,**fields))
                print(stage,w,which,fields['specific'],fields['shared'],flush=True)
    if tables:dump(dest/'cross.csv',tables)
    dump(dest/'audit.csv',audit);seal(dest,link)

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    for token in sys.argv[1:]:
        name,w=token.split('.')
        one(name,int(w))

