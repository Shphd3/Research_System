"""E04 holdout measurement, all vocabulary scores FP32 and no family-conditioned global pool."""
from collections import defaultdict
import numpy as np
import torch
from qwen_common import *
from qwen_auto import formal_panel


def bank(seed):return {a:Expert(a,seed).cuda() for a in ARMS}


def put_state(arms,st):
    for a,m in arms.items():m.load_state_dict(st['models'][a])


def project_choices(model,features,row,classes):
    names=list(features);batch=len(row['labels'])
    if not names:return {}
    inputs=torch.cat([features[a][:,0].float() for a in names],dim=0)
    rep={k:np.concatenate([row[k]]*len(names)) for k in ('labels','choices','answer_ids')}
    scored=dense_outputs(inputs,model,rep,classes)
    return {a:{k:x[i*batch:(i+1)*batch] for k,x in scored.items()} for i,a in enumerate(names)}


def project_wiki(model,features,ids,pos):
    # A single full FP32 vocabulary multiplication covers multiple arms of the same
    # document batch. The model-specific causal hidden vectors are already fixed.
    names=list(features);group=len(names);b,width=pos.shape
    all_h=torch.stack([features[a].float() for a in names])
    target=ids.gather(1,pos+1)[None].expand(group,-1,-1)
    columns=max(1,min(width,384//(group*b)));losses=[]
    for j in range(0,width,columns):
        h=all_h[:,:,j:j+columns];g=target[:,:,j:j+columns]
        pred=F.linear(h.reshape(-1,h.shape[-1]),model.fp32_head)
        losses.append(F.cross_entropy(pred,g.reshape(-1),reduction='none').reshape_as(g))
    values=cpu(torch.cat(losses,dim=-1))
    return {a:values[i] for i,a in enumerate(names)}


def cache_at(model,ids,pos,raw_pos=None):
    if raw_pos is None:return prepare_cache(model,ids,pos)
    joined=torch.cat((pos,raw_pos),1);c=prepare_cache(model,ids,joined)
    c.routing_start=c.start[:,1:2]
    c.start=c.start[:,:1];c.native=c.native[:,:1];c.positions=c.positions[:,:1]
    c.rope=tuple(a[:,:,:1] for a in c.rope)
    return c


def cache_inputs(model,row):
    ids,pos=arrays(row);raw=tensor(row['raw_lengths'][:,None]-1) if 'raw_lengths' in row else None
    c=cache_at(model,ids,pos,raw)
    return c,baseline(model,c)


def outputs(model,cache,base,arms,stats,bias,labels,perm):
    policies={a:gate_policy(e,getattr(cache,'routing_start',cache.start),stats,bias if a=='gate' else None) for a,e in arms.items()}
    rr=routes_for(labels,policies['gate'][2],perm)
    hs={'course':cache.native}
    for a,e in arms.items():hs[a]=adapted(model,cache,base,e,rr[a],policies[a][0])
    return hs,rr,policies


@torch.inference_mode()
def entity(model,arms,stats,bias,source,indices,classes,seed,batch=24):
    bins=defaultdict(list)
    for off in range(0,len(indices),batch):
        row=take(source,indices[off:off+batch]);cache,base=cache_inputs(model,row)
        lab=tensor(row['family_id'])[:,None]
        perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(lab)))
        hs,rr,pol=outputs(model,cache,base,arms,stats,bias,lab,perm)
        for a,scores in project_choices(model,hs,row,classes).items():
            for k,v in scores.items():bins[a+'__'+k].append(v)
            bins[a+'__route'].append(cpu(rr[a][:,0]).astype(np.int8) if a not in ('shared','course') else np.full(len(lab),-1,np.int8))
        bins['gate__probs'].append(cpu(pol['gate'][1][:,0]))
    out={k:np.concatenate(v) for k,v in bins.items()}
    for k in ('row_id','frequency','family_id','combo_id','shell_id','labels','answer_ids','u_ids','lengths','choices','evidence_pos','global_labels','path_answer_ids','world_id','closure_id','query_actor','raw_lengths','selector_input_tokens','bridge_input_tokens','predicted_files','generated_u'):
        if k in source:out[k]=source[k][indices]
    return out


def independent_permutation(n,seed):
    cyc=np.random.default_rng(seed).permutation(n)
    perm=np.arange(n);perm[cyc]=np.roll(cyc,1);return perm


@torch.inference_mode()
def wiki_measure(model,arms,stats,bias,seed,split='dev',full=False,forced=False):
    data,domains=langs(split);ix=np.arange(len(data)) if full else wiki_dev_indices(domains,4)
    pp=wiki_dev_columns(full);bank_cpu=[]
    # Compute the deployed route from each document's own causal prefix.
    for off in range(0,len(ix),4):
        x=tensor(np.asarray(data[ix[off:off+4]]).copy());pos=tensor(np.broadcast_to(pp,(len(x),len(pp))).copy())
        c=prepare_cache(model,x,pos);bank_cpu.append(cpu(gate_policy(arms['gate'],c.start,stats,bias)[2]))
    gate=np.concatenate(bank_cpu);random={}
    for i,name in enumerate(('random_oracle','random_gate')):
        random[name]=gate[independent_permutation(len(ix),32911+seed+i*101)]
        assert np.array_equal(np.sort(gate,axis=0),np.sort(random[name],axis=0))
    out=defaultdict(list)
    for off in range(0,len(ix),2):
        sub=slice(off,min(off+2,len(ix)));ids=tensor(np.asarray(data[ix[sub]]).copy());pos=tensor(np.broadcast_to(pp,(len(ids),len(pp))).copy())
        c=prepare_cache(model,ids,pos);base=baseline(model,c)
        features={'frozen_native':native(model,ids,pos),'course':c.native};g=tensor(gate[sub])
        for a,e in arms.items():
            gain=gate_policy(e,c.start,stats)[0]
            rt=tensor(random[a][sub]) if a in random else (torch.zeros_like(g) if a=='shared' else g)
            features[a]=adapted(model,c,base,e,rt,gain)
            if forced and a in ('oracle','readout'):
                for j in range(4):
                    features[a+'_forced'+str(j)]=adapted(model,c,base,e,torch.full_like(g,j),gain)
        for name,values in project_wiki(model,features,ids,pos).items():out[name].append(values)
    arrays={k:np.concatenate(z) for k,z in out.items()}
    arrays.update(row=ix,domain=domains[ix],position=pp,gate_route=gate.astype(np.int8),
                  random_oracle_route=random['random_oracle'].astype(np.int8),random_gate_route=random['random_gate'].astype(np.int8))
    return arrays


def write_conditions(folder,model,arms,stats,bias,seed,split,views,classes,rare_only=False):
    folder.mkdir(parents=True,exist_ok=True)
    for variant,d in views:
        fp=folder/f'{split}_d{d}_{variant}.npz'
        if fp.exists():continue
        p=formal_panel(model,seed,split,variant,d);ix=rare_indices(p) if rare_only else np.arange(len(p['labels']))
        rec=entity(model,arms,stats,bias,p,ix,classes,seed)
        compressed(fp,**rec)
