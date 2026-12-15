"""Three pre-answer probes; paired, bidirectional native-write patches.

Analysis of every edited version remains paired on the original story.
"""
import argparse,json,hashlib
from collections import defaultdict
import numpy as np,pandas as pd,torch
from b_panels import B,SEEDS,save
from b_model import Reader,select,random_orthogonal
from reasoning_probes import tokenize,weather_cases

def asrow(obj):return {k:v for k,v in obj.items() if k not in ('ids','token_spans')}
def weather_rows(reader):
    """All 32 crossed stories, plus two name variants of the eight collect stories.

    Physical collect/leave is balanced 24:24 and both code orders represented.
    Related variants of a template always share its bootstrap unit.
    """
    raw=[r for r in weather_cases() if r['probe'] in ('destination','weather','decision')]
    collect={r['id'] for r in raw if r['probe']=='decision' and r['variant']=='original' and r['gold']==0}
    result=[]
    for r in raw:
        result.append(tokenize(r.copy(),reader.r.tokenizer))
        if r['id'] in collect:
            for shift,nm in ((32,'Ava'),(64,'Max')):
                obj=dict(r,id=f"weather-{int(r['id'][-2:])+shift:02d}",text=r['text'].replace('Lin travels',nm+' travels'))
                result.append(tokenize(obj,reader.r.tokenizer))
    return result

@torch.inference_mode()
def run(name,reader=None):
    reader=reader or Reader(name);rows=weather_rows(reader)
    bykey={};stats=[];mass=[];tail={};codes={};norms=[];residuals={l:[] for l in reader.layers}
    for start in range(0,len(rows),8):
        rr=rows[start:start+8]; scores,cap=reader.score([r['ids'] for r in rr],[r['answer_ids'] for r in rr],True)
        lens=torch.as_tensor([len(r['ids']) for r in rr],device=reader.device)
        for l in reader.layers:
            raw=cap['res',l].float()
            if reader.r.gated:
                zz,recon=reader.residual_encoding(l,select(raw,lens));err=select(raw,lens)-recon
                residuals[l].extend(err.cpu().half().numpy())
            for n,r in enumerate(rr):
                key=(r['id'],r['probe'],r['variant']);bykey[key]=r
                bykey[key]['margin0']=scores[n];tail[key,l]=cap['write',l][n].detach()
                if reader.r.gated:codes[key,l]=zz[n].cpu().numpy()
                en=raw[n,:len(r['ids'])].square().sum(-1); norms.append(dict(id=r['id'],probe=r['probe'],variant=r['variant'],model=name,layer=l,pos0_energy=float(en[0]/en.sum()),decision_residual_l2=float(err[n].norm()) if reader.r.gated else None,decision_input_l2=float(en[-1].sqrt())))
        for n,r in enumerate(rr):
            nonfirst=cap['nonfirst_mass'][n].mean(0);native=cap['native_mass'][n].mean(0)
            key=(r['id'],r['probe'],r['variant'])
            stats.append(dict(id=r['id'],probe=r['probe'],variant=r['variant'],gold=r['gold'],margin0=scores[n],p_gold=float(torch.sigmoid(torch.tensor(scores[n]*(1-2*r['gold'])))),correct=int((scores[n]<0)==bool(r['gold'])),model=name))
            for sn,(a,b) in r['token_spans'].items():
                mass.append(dict(id=r['id'],probe=r['probe'],variant=r['variant'],span=sn,text=r['text'][slice(*r['spans'][sn])],mass_nonfirst=float(nonfirst[max(a,1)-1:b-1].sum()),pos0_native=float(native[0]),target_t=len(r['ids'])-1,start=a,end=b,model=name,layer=reader.full))
    pd.DataFrame(stats).to_csv(B/f'weather_{name}_scores.csv',index=False)
    pd.DataFrame(mass).to_csv(B/f'weather_{name}_attention.csv',index=False)
    pd.DataFrame(norms).to_csv(B/f'weather_{name}_energy.csv',index=False)
    save(B/f'weather_{name}_text.jsonl',[asrow(r) for r in rows])
    if reader.r.gated:
        ids=[];zs={l:[] for l in reader.layers}
        for r in rows:
            if r['variant']=='original':continue
            key=(r['id'],r['probe'],r['variant']);orig=(r['id'],r['probe'],'original');base=bykey[orig];ident='::'.join(key)
            # Full crossing is balanced in output codes; for the physical action
            # the exact-rule truth table is 8 collect and 24 leave (see scores).
            ids.append(dict(id=ident,case=r['id'],corpus='weather',family=f"weather_layout_{int(r['id'][-2:])%2}",probe=r['probe'],operation={'weather':'change_weather_binding','irrelevant':'change_bag_color','destination':'change_destination'}[r['variant']],variant=r['variant'],orig=base['text'],edited=r['text'],gold_orig=base['labels'][base['gold']],gold_edited=r['labels'][r['gold']]))
            for l in reader.layers:zs[l].append(codes[key,l]-codes[orig,l])
        save(B/'weather_metadata.jsonl',ids)
        for l in reader.layers:
            np.savez_compressed(B/f'weather_delta_L{l}.npz',ids=np.asarray([r['id'] for r in ids]),delta=np.stack(zs[l]))
            np.savez_compressed(B/f'weather_residual_L{l}.npz',keys=np.asarray([(r['id'],r['probe'],r['variant']) for r in rows]),error=np.asarray(residuals[l]))
    patches=[]
    for l in reader.layers:
        jobs=[]
        for r in rows:
            if r['variant']!='original':continue
            a=(r['id'],r['probe'],'original');control=(r['id'],r['probe'],'irrelevant')
            for edit in ('weather','destination'):
                b=(r['id'],r['probe'],edit)
                for flip,(rec,don) in enumerate(((a,b),(b,a))):
                    row=bykey[rec];target=bykey[don];delta=tail[don,l]-tail[rec,l]
                    ctl=(tail[control,l]-tail[a,l])*(1-2*flip)
                    digest=int.from_bytes(hashlib.sha256(('|'.join(rec)+edit+str(l)).encode()).digest()[:4],'little')
                    for method,subseed,d in [('zero',0,torch.zeros_like(delta)),('related',0,delta),('irrelevant',0,ctl)]+[('random',s,random_orthogonal(delta.float(),digest+s)) for s in SEEDS]:
                        jobs.append((row,target,edit,flip,method,subseed,d))
        for start in range(0,len(jobs),24):
            chunk=jobs[start:start+24]
            vals=reader.score([j[0]['ids'] for j in chunk],[j[0]['answer_ids'] for j in chunk],patch=(l,torch.stack([j[-1] for j in chunk])))
            for (r,t,e,rv,m,seed,d),v in zip(chunk,vals):
                patches.append(dict(model=name,layer=l,module='actual_dual_tail_write' if name.startswith('dual06') else ('linear_mixer_full' if name=='qwen35' and l==12 else 'native_OV_bottom70pct_output'),id=r['id'],probe=r['probe'],edit=e,direction='reverse' if rv else 'forward',method=m,seed=seed,logic_flips=int(r['gold']!=t['gold']),target_gold=t['gold'],before_margin0=r['margin0'],after_margin0=v,delta_to_donor_gold=(v-r['margin0'])*(1-2*t['gold']),norm=float(d.norm())))
        print(name,'patched',l,len(jobs),flush=True)
    pd.DataFrame(patches).to_csv(B/f'weather_{name}_patches.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');run(p.parse_args().model)
