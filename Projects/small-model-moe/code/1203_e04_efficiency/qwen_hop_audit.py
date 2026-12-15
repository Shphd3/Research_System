"""Read-only hop and counterfactual audit on extra dossiers excluded from gate selection."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from qwen_common import OUT, ROOT, TOK, LookupModel, compressed, digest, dump, logits
from split_model import HEAD, H, KV


def fact_positions(text, token_positions):
    encoded = TOK.encode(text, add_special_tokens=False)
    lines = text.splitlines(keepends=True)
    ends = np.cumsum(list(map(len, lines)))
    result = []
    for position in token_positions:
        char = encoded.offsets[int(position)][1] - 1
        line = int(np.searchsorted(ends, char, side='right'))
        line_end = int(ends[line]) - len(lines[line]) + len(lines[line].rstrip('\r\n')) - 1
        terminal = next(i for i, (a,b) in enumerate(encoded.offsets) if a <= line_end < b)
        result.append(terminal)
    return result


def observations(docs, archive, variant, indices):
    data = []
    for i in indices:
        doc = docs[i]
        text = doc['versions'][variant]['text']
        tokens = TOK.encode(text, add_special_tokens=False).ids
        assert tokens == archive['input_ids'][i,:archive['lengths'][i]].tolist()
        positions = [len(tokens)-1]
        tokens += TOK.encode('\nThe intermediate entity is',add_special_tokens=False).ids
        positions.append(len(tokens)-1)
        tokens += [int(archive['u_ids'][i])]
        tokens += TOK.encode('. Its requested property is',add_special_tokens=False).ids
        positions.append(len(tokens)-1)
        color = ('red','blue')[doc['family_id'] % 2]
        question = f"\nIn the {color} file, what code is assigned to {doc['u']}?\nAnswer:"
        tokens += TOK.encode(question,add_special_tokens=False).ids
        positions.append(len(tokens)-1)
        evidence = archive['evidence_pos'][i].tolist()
        terminal = fact_positions(text,evidence)
        data.append((i,tokens,positions,evidence+terminal))
    return data


@torch.inference_mode()
def score(model, data, archive, device):
    result = {}
    for at in range(0,len(data),8):
        batch = data[at:at+8]
        indices = np.array([r[0] for r in batch])
        length = max(len(r[1]) for r in batch)
        ids = torch.tensor([r[1]+[0]*(length-len(r[1])) for r in batch],device=device)
        pos = torch.tensor([r[2] for r in batch],device=device)
        source = torch.tensor([r[3] for r in batch],device=device)
        h,trace = model.forward_features(ids,pos,capture=range(12,18))
        vocab = logits(model,h)
        out = {'row_id':archive['row_id'][indices],'family':archive['family_id'][indices],
               'frequency':archive['frequency'][indices],'source_pos':source.cpu().numpy()}
        for j,name in enumerate(('answer','bridge','known_u_generic','known_u_color')):
            opts = torch.tensor(archive['u_choices' if j==1 else 'choices'][indices],device=device).long()
            truth = torch.tensor(archive['u_ids' if j==1 else 'answer_ids'][indices],device=device).long()
            sel = vocab[:,j].gather(1,opts)
            out[name+'_correct'] = (opts.gather(1,sel.argmax(1,keepdim=True))[:,0]==truth).cpu().numpy()
            out[name+'_p4'] = (sel.softmax(-1)*(opts==truth[:,None])).sum(-1).cpu().numpy()
        masses=[]
        for la in range(12,18):
            q=trace[la]['q'];k=trace[la]['k'].repeat_interleave(H//KV,1)
            query=q.gather(2,pos[:,:1,None].unsqueeze(1).expand(-1,H,-1,HEAD))
            z=((query@k.transpose(-1,-2)).squeeze(2).float()/HEAD**.5)
            z=z.masked_fill(torch.arange(k.shape[-2],device=device)[None,None,:]>pos[:,None,:1],-torch.inf)
            probs=z.softmax(-1).gather(2,source[:,None,:].expand(-1,H,-1))
            masses.append(probs.cpu().numpy())
        out['per_layer_head_mass']=np.stack(masses,axis=1)
        for k,val in out.items():result.setdefault(k,[]).append(val)
    return {k:np.concatenate(v) for k,v in result.items()}


def audit(seed,version,steps,device='cuda',per=16):
    import json
    data_folder=ROOT/('data_qwen_'+version)
    docs=[json.loads(v) for v in (data_folder/'diagnostic.jsonl').read_text().splitlines()]
    all_np={};all_views={};dest=OUT/f'hop_diagnostic_{version}_{seed}';dest.mkdir(exist_ok=True)
    for v in ('orig','key_edit'):
        name='diagnostic'+('' if v=='orig' else '_key_edit')+'.npz'
        with np.load(data_folder/name) as z:r={k:z[k] for k in z.files}
        idx=np.sort(np.concatenate([np.flatnonzero(r['combo_id']==c)[:per] for c in range(16)]))
        all_np[v]=r;all_views[v]=observations(docs,r,v,idx)
    receipts={}
    for step in steps:
        ck=OUT/f'course_{version}_{seed}'/f'course_step_{step}.pt'
        if not ck.is_file():continue
        name=f'{step:04}_{per}per'
        if (dest/(name+'.json')).is_file():continue
        model=LookupModel.from_checkpoint(ck,device=device);stats={}
        for v in ('orig','key_edit'):stats[v]=score(model,all_views[v],all_np[v],device)
        ori,edit=stats['orig'],stats['key_edit'];assert np.array_equal(ori['row_id'],edit['row_id'])
        rows=[]
        for freq in (16,8,3,1):
            mask=ori['frequency']==freq
            for key in ('answer','bridge','known_u_generic','known_u_color'):
                a,b=ori[key+'_correct'][mask],edit[key+'_correct'][mask]
                rows.append(dict(frequency=freq,probe=key,n=int(mask.sum()),orig=int(a.sum()),key_edit=int(b.sum()),both=int((a&b).sum())))
        compressed(dest/(name+'.npz'),**{v+'__'+k:a for v,stats_v in stats.items() for k,a in stats_v.items()})
        dump(dest/(name+'.json'),dict(seed=seed,version=version,step=step,checkpoint_sha=digest(ck),dataset_sha=digest(data_folder/'diagnostic.npz'),scope='separate diagnostic only, no model selection',source_order=['first canonical value','second canonical value','end of first fact','end of second fact'],counts=rows))
        print(version,seed,step,[(r['frequency'],r['probe'],r['orig'],r['both'],r['n']) for r in rows],flush=True)
        del model


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);p.add_argument('--version',choices=('single','signpost'),required=True)
    p.add_argument('--steps',nargs='+',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--per-combo',type=int,default=16);a=p.parse_args();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    audit(a.seed,a.version,a.steps,a.device,a.per_combo)
