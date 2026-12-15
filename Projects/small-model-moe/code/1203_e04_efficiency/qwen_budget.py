"""Select native Q/O update amplitudes on separate full Wiki dev articles; audit held-out costs."""
from collections import defaultdict
import numpy as np
import torch
from qwen_common import *
from qwen_auto import formal_panel
from qwen_measure import bank,put_state,cache_inputs,project_choices,project_wiki


LEVELS=(1.,.75,.5,.25,0.)


def tag(value):return f'a{int(100*value):03}'


@torch.inference_mode()
def scaled_wiki(m,arms,stats,bias,seed,split,source,settings):
    data,dom=langs(split);positions=wiki_dev_columns(True)
    with np.load(source) as z:
        refs={k:z[k] for k in ('course','frozen_native','gate_route','random_gate_route','random_oracle_route')}
        if not np.array_equal(z['row'],np.arange(len(data))) or not np.array_equal(z['position'],positions):raise ValueError('Budget comparison requires complete Wiki development/confirmation')
    out=defaultdict(list)
    # Same document pairs as the unit-amplitude Wiki reference, including BF16 frontend.
    for off in range(0,len(data),2):
        sub=slice(off,min(len(data),off+2));x=tensor(np.asarray(data[sub]).copy())
        pos=tensor(np.broadcast_to(positions,(len(x),len(positions))).copy());c=prepare_cache(m,x,pos);base=baseline(m,c)
        g=tensor(refs['gate_route'][sub]);features={}
        for a,alphas in settings.items():
            e=arms[a];gain=gate_policy(e,c.start,stats)[0]
            r=tensor(refs[a+'_route'][sub]) if a.startswith('random_') else (torch.zeros_like(g) if a=='shared' else g)
            for alpha in alphas:
                features[a+'__'+tag(alpha)]=adapted(m,c,base,e,r,gain*alpha)
        for name,values in project_wiki(m,features,x,pos).items():out[name].append(values)
    out={k:np.concatenate(v) for k,v in out.items()}
    return dict(out,frozen_native=refs['frozen_native'],course=refs['course'],domain=dom,position=positions)


@torch.inference_mode()
def task(m,arms,stats,bias,seed,split,v,final,classes):
    pp=formal_panel(m,seed,split,v);stor=defaultdict(list)
    for off in range(0,len(pp['labels']),24):
        ix=np.arange(off,min(len(pp['labels']),off+24));row=take(pp,ix);c,b=cache_inputs(m,row)
        inp=getattr(c,'routing_start',c.start);pol={a:gate_policy(e,inp,stats,bias if a=='gate' else None) for a,e in arms.items()}
        perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(ix)))
        routes=routes_for(tensor(row['family_id'])[:,None],pol['gate'][2],perm)
        features={a:c.native if alpha==0 else adapted(m,c,b,arms[a],routes[a],pol[a][0]*alpha) for a,alpha in final.items()}
        for a,rec in project_choices(m,features,row,classes).items():
            for k,y in rec.items():stor[a+'__'+k].append(y)
            stor[a+'__route'].append(cpu(routes[a][:,0]) if a!='shared' else np.full(len(ix),-1,np.int8))
    out={k:np.concatenate(z) for k,z in stor.items()};out.update({k:pp[k] for k in ('row_id','frequency','family_id','answer_ids','choices')})
    return out


def prepare(seed):
    decision=OUT/'selection.json'
    if not decision.is_file():raise RuntimeError('Model selection must be sealed before amplitude audit')
    selected=jread(decision)['seeds'][str(seed)]['arms']
    points=sorted({600}|{selected[a]['first_unconstrained_step'] for a in ARMS if selected[a]['first_unconstrained_step'] is not None})
    fold=OUT/f'fit_{seed}';dest=OUT/f'budget_{seed}';dest.mkdir(exist_ok=True);seal=dest/'choices.json'
    if seal.exists():return jread(seal)
    stats=torch.load(fold/'normalizer.pt',map_location='cuda',weights_only=False)
    model,_=qualified(seed);m=LookupModel.from_checkpoint(model)
    needs=any(max(v['wiki_dev_delta'][a] for a in ARMS)>.04 for v in jread(fold/'timeline.json'))
    result=dict(seed=seed,method='largest of 1,.75,.5,.25,0 whose full 55,296 dev-token base-relative delta is <=.04; scale Q/O or readout updates only; ordinary gate remains unchanged',relevant=needs,course_sha=digest(model),selection_sha=digest(decision),points={})
    if needs:
        for step in points:
            snap=fold/f'step_{step:03}';store=dest/f'step_{step:03}';store.mkdir(exist_ok=True)
            st=torch.load(snap/'adapters.pt',map_location='cuda',weights_only=False);arms=bank(seed);put_state(arms,st)
            with np.load(snap/'wiki_dev.npz') as w:
                native=w['frozen_native'];dl={a:{'1.0':float((w[a]-native).mean()),'0.0':float((w['course']-native).mean())} for a in ARMS}
                if native.shape!=(288,192):raise ValueError('Full Wiki required')
            settings={a:LEVELS[1:-1] for a in ARMS if dl[a]['1.0']>.04}
            if settings:
                fp=store/'wiki_dev_amplitudes.npz'
                if not fp.exists():compressed(fp,**scaled_wiki(m,arms,stats,st['bias'],seed,'dev',snap/'wiki_dev.npz',settings))
                with np.load(fp) as z:
                    for a in settings:
                        for alpha in LEVELS[1:-1]:dl[a][str(alpha)]=float((z[a+'__'+tag(alpha)]-z['frozen_native']).mean())
            final={a:next((alpha for alpha in LEVELS if str(alpha) in dl[a] and dl[a][str(alpha)]<=.04),None) for a in ARMS}
            result['points'][str(step)]=dict(alphas=final,dev_deltas=dl)
    immutable_json(seal,result);return result


def confirm_budget(seed):
    plan=prepare(seed);folder=OUT/f'budget_{seed}';f=OUT/f'fit_{seed}';c=OUT/f'confirm_{seed}'
    if not any((c/n).exists() for n in ('primary_confirmation.json','result.json')):raise RuntimeError('First finish the ordinary fixed confirmation')
    if (folder/'result.json').exists():return
    ck,_=qualified(seed);m=LookupModel.from_checkpoint(ck);stats=torch.load(f/'normalizer.pt',map_location='cuda',weights_only=False)
    classes=candidates(panel('train'));records=[]
    for sk,item in plan['points'].items():
        step=int(sk);snap=f/f'step_{step:03}';hold=c/f'step_{step:03}';out=folder/f'step_{step:03}'
        st=torch.load(snap/'adapters.pt',map_location='cuda',weights_only=False);arms=bank(seed);put_state(arms,st)
        alphas=item['alphas'];middle={a:[v] for a,v in alphas.items() if v not in (None,1.,0.)}
        wf=out/'wiki_test_amplitudes.npz'
        if middle and not wf.exists():compressed(wf,**scaled_wiki(m,arms,stats,st['bias'],seed,'test',hold/'wiki_test.npz',middle))
        with np.load(hold/'wiki_test.npz') as z:
            wiki={a:float((z[a if v==1 else 'course']-z['frozen_native']).mean()) if v in (1.,0.) else None for a,v in alphas.items()}
        if middle:
            with np.load(wf) as z:
                for a,(v,) in middle.items():wiki[a]=float((z[a+'__'+tag(v)]-z['frozen_native']).mean())
        for v in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit'):
            tgt=out/f'test_{v}.npz'
            if middle and not tgt.exists():compressed(tgt,**task(m,arms,stats,st['bias'],seed,'test',v,{a:x[0] for a,x in middle.items()},classes))
        for a,v in alphas.items():
            if v is None:continue
            arm='course' if v==0 else a;d0=hold if v in (0.,1.) else out
            prefix='test_d0_' if v in (0.,1.) else 'test_'
            for typ,one,two in [('key','orig','key_edit'),('strict_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
                with np.load(d0/(prefix+one+'.npz')) as zo,np.load(d0/(prefix+two+'.npz')) as zk:
                    for family in range(4):
                        ix=(zo['frequency']==1)&(zo['family_id']==family)
                        both=(zo[arm+'__pred4'][ix]==zo['answer_ids'][ix])&(zk[arm+'__pred4'][ix]==zk['answer_ids'][ix])
                        records.append(dict(seed=seed,step=step,arm=a,alpha=v,variant=typ,family=family,n=int(ix.sum()),both=int(both.sum()),
                                            dev_wiki=item['dev_deltas'][a][str(v)],test_wiki=wiki[a],within_confirmation_budget=wiki[a]<=.05))
    dump(folder/'result.json',dict(seed=seed,applied=plan['relevant'],choices_sha=digest(folder/'choices.json'),paired=records))
