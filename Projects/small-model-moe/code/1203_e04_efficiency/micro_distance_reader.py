"""Post-hoc CPU check on 128 fixed G2 dossiers: position-only changes at the learned L4.H2 reader."""
import json
import numpy as np
import pandas as pd
import torch
from micro_panel import ROOT,PREP,SEEDS,read_panel
from micro_network import TwoHop
from micro_score import pack,take
from micro_run import rows_after

@torch.no_grad()
def run(seed):
    path=ROOT/'results/micro_pilot'/f'G2bind_{seed}';dest=path/'long_distance_reader.csv'
    if dest.exists() or not (path/'complete.json').exists():return
    torch.set_num_threads(2);meta=json.loads((PREP/'manifest.json').read_text())
    m=TwoHop('G2',seed).eval();m.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    base=read_panel('test');indices=rows_after(base,248,8);records=[]
    for d in (0,128,256):
        panels={v:read_panel('test',variant=v,distance=d) for v in ('orig','key_edit')}
        for view,p in panels.items():
            assert np.all(p['lengths'][indices].astype(int)-base['lengths'][indices].astype(int)==d)
            for k in range(0,len(indices),16):
                ix=indices[k:k+16];b=take(p,ix);rows=torch.arange(len(ix))[:,None];fam=torch.from_numpy(b['family_id'].astype(np.int64))
                def estimate(mode,fixed_u=None):
                    def one(emitted=None):
                        ids,positions=pack(b,meta,'cpu',emitted);rr=rows.expand_as(positions);correct_slot=torch.from_numpy(b['evidence_pos'].astype(np.int64))[:,:positions.size(1)];buffers={}
                        def qkv(module,args,out):
                            h=out.view(len(ix),ids.size(1),3,4,64);h=h.clone() if mode else h
                            if mode:
                                q=h[rr,positions,0,2];cos=m.rope.cos[d];sine=mode*m.rope.sin[d]
                                even=q[...,::2];odd=q[...,1::2]
                                h[rr,positions,0,2]=torch.stack([even*cos-odd*sine,odd*cos+even*sine],-1).flatten(-2)
                            q=h[rr,positions,0,2];kk=h[:,:,1,2]
                            qr=m.rope(q[:,None],positions)[:,0];kr=m.rope(kk[:,None],torch.arange(ids.size(1)))[:,0]
                            logits=qr@kr.transpose(1,2)/8;mass=logits.masked_fill(torch.arange(ids.size(1))[None,None,:]>positions[:,:,None],-torch.inf).softmax(-1)
                            buffers['mass']=mass.gather(-1,correct_slot[:,:,None])[:,-1,0].cpu().numpy()
                            if mode:return h.reshape_as(out)
                        h=m.layers[4].qkv.register_forward_hook(qkv)
                        try:z,_,_,_=m.decode(ids,positions,fam)
                        finally:h.remove()
                        return m.project(z[:,-1]),buffers['mass']
                    if fixed_u is None:
                        ul,mass_u=one();u=ul.argmax(-1).numpy()
                    else:
                        u=fixed_u;mass_u=np.full(len(ix),np.nan)
                    yl,mass_y=one(u);scores=yl.gather(1,torch.from_numpy(b['choices'].astype(np.int64)));y=scores.argmax(-1).numpy()
                    return u,y,mass_u,mass_y
                for sign in ((0,-1,1) if d else (0,)):
                    for usage in ('self','given_gold'):
                        u,y,um,ym=estimate(sign,b['u_ids'] if usage=='given_gold' else None)
                        for i,id_ in enumerate(ix):
                            records.append(dict(seed=seed,row_id=id_,family=b['family_id'][i],frequency=b['frequency'][i],view=view,extra_distance=d,
                                 query_position_shift=sign*d,intermediate=usage,correct_u=u[i]==b['u_ids'][i],correct_y=y[i]==b['labels'][i],
                                 true_source_mass_u=um[i],true_source_mass_y=ym[i]))
    pd.DataFrame(records).to_csv(dest,index=False)

if __name__=='__main__':
    for seed in SEEDS:run(seed)
