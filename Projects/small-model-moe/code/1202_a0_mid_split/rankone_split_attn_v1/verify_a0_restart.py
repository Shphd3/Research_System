"""Exercise the production model, dynamic optimizer, checkpoint and restore together."""
from pathlib import Path
import copy,json,tempfile
import torch
from a0_formal import SplitA0,import_native,optimizers,snapshot,write
from rankone import ExtractionScheduler,rankone_modules
from train import prepare_rank_shapes

root=Path(__file__).resolve().parent
cfg=json.loads((root/'configs/a0_8l_mid_split_hier_qo_submit.json').read_text())
native,*_=import_native(cfg)
base=cfg['a0_reference']['native_contract']['model']
base.update(vocab_size=83,hidden_size=32,intermediate_size=40,head_dim=8,num_attention_heads=4,
            num_key_value_heads=2,max_position_embeddings=16,ce_chunk_tokens=8)
cfg['model'].update(vocab_size=83,hidden_size=32,intermediate_size=40,head_dim=8,num_attention_heads=4,
                    num_key_value_heads=2,max_seq_len=16)
cfg['rankone']['direction_stability'].update(interval_steps=1,phase_offset_steps=0)
device=torch.device('cuda:0')
def fresh():
    torch.manual_seed(17)
    return SplitA0(native(base),cfg).to(device)
def assemble(m):
    return (*optimizers(m,cfg),ExtractionScheduler(cfg['rankone'],m))
def update(m,reg,geo,sch,x,y,step):
    m.zero_grad(set_to_none=True)
    for b in m.layers:b.moe.begin_load_step()
    with torch.autocast('cuda',torch.bfloat16):
        ce,n,b,o,_=m(x,y,step-1)
        loss=ce/n+.01*b+.0001*o
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    for group in reg.param_groups:group['lr']=.0003*min(1.,(step-1)/1000)
    geo.defaults['lr']=reg.param_groups[0]['lr']
    reg.step();geo.step()
    for b in m.layers:b.moe.end_load_step(.001)
    r=sch.run(m,step,1e-6)
    if r.changed:geo.on_extraction(r.replacements)
    return float(loss),len(r.events)
m=fresh();reg,geo,sch=assemble(m);g=torch.Generator().manual_seed(477)
batches=[torch.randint(0,83,(2,12),generator=g).to(device) for _ in range(5)]
history=[]
for i,seq in enumerate(batches[:4],1):
    l,n=update(m,reg,geo,sch,seq[:,:-1],seq[:,1:],i);history.append((i,l,n))
ranks={name:layer.rank for name,layer in rankone_modules(m)}
assert len(ranks)==16 and min(ranks.values())>=1,ranks
with tempfile.TemporaryDirectory() as tmp:
    file=Path(tmp)/'resume.pt'
    snapshot(file,m,reg,geo,sch,cfg,'fixture',4,88,[],0,1)
    s=torch.load(file,map_location='cpu')
    restored=fresh();prepare_rank_shapes(restored,s['ranks'])
    restored.load_state_dict(s['model'])
    reg2,geo2,sch2=assemble(restored)
    reg2.load_state_dict(s['optimizer']);geo2.load_state_dict(s['geometry']);sch2.load_state_dict(s['scheduler'])
    x,y=batches[4][:,:-1],batches[4][:,1:]
    l1,_=update(m,reg,geo,sch,x,y,5);l2,_=update(restored,reg2,geo2,sch2,x,y,5)
    pairs=zip(m.named_parameters(),restored.named_parameters());peaks=[]
    for (n,p),(n2,q) in pairs:
        assert n==n2
        if p.numel():peaks.append(float((p-q).abs().max()))
    assert abs(l1-l2)<1e-6 and max(peaks)<1e-6,(l1,l2,max(peaks))
    print('PASS',max(peaks),l1,l2)
    write(root/'audit/hybrid_resume.json',dict(status='PASS',device=torch.cuda.get_device_name(),geometry_matrices=len(ranks),
        rank_after_4=ranks,history=history,next_loss_direct=l1,next_loss_restored=l2,max_parameter_absolute_difference=max(peaks),
        fixture='8-layer miniature, CUDA BF16, stability checks compressed to every step; formal optimizer/save/restore'))
