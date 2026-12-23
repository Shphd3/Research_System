from pathlib import Path
import json, sys, torch,hashlib,numpy as np
import pair_single as tr,train_d3_v6_ceiling as src
tr.compat.install(src)
import v7_arch as arch
base,out=map(Path,sys.argv[1:])
assert Path(arch.__file__).parent==out/'src'
cfg0=json.loads((base/'run_base/config.json').read_text())['model']
sm=json.loads((base/'run_base/smoke.json').read_text())
assert sorted(tr.single.MILESTONES)==[100,250,500,1000,3000,6000,15259,30518,45777,61036,76294]
u=np.memmap(out/'input/train.bin',dtype=np.uint16,mode='r')
idx=tr.runner.Sampler(len(u)//1024,8,42).next_update(16)
assert idx.tolist()==sm['row_indices']
assert hashlib.sha256(u[:len(u)//1024*1024].reshape(-1,1024)[idx].astype(np.int64).tobytes()).hexdigest()==sm['input_sha256']
expected=list(range(1,10))
cfg=tr.model_config(src,arch,'fixed')
assert cfg==dict(cfg0,kv_refresh_loops=expected)
torch.manual_seed(42)
m=tr.build_model(arch,cfg)
assert sorted(m.ref_set)==expected and [g.out_features for g in m.slot_gates]==list(range(8,41,4))
n=sum(a.numel() for a in m.parameters())
assert n==291350366+61600,n
print('fixed match init, first data, 11 saves, writes',[0]+sorted(m.ref_set),'params',n,flush=True)
print('base_init',sm['initial_model_sha256'])
print('fixed_init',tr.single.parameter_digest(m))
print('data_first',sm['input_sha256'])
full = out.parent / '1222_v7full' / 'run_full'
assert cfg==json.loads((full/'config.json').read_text())['model']
assert tr.single.parameter_digest(m)==json.loads((full/'smoke.json').read_text())['initial_model_sha256']
for t in expected:
    blocked=m.history_blocked[t,:t+1]
    keep=[i for i in range(t+1) if i in [0,1,2,4,7] or i==t]
    assert (~blocked).nonzero().flatten().tolist()==keep
    logits=torch.arange(4*(t+1),dtype=torch.float32).view(4,t+1)
    w=logits.masked_fill(blocked,-torch.inf).softmax(-1)
    assert (w[:,blocked]==0).all()
    torch.testing.assert_close(w[:,keep],logits[:,keep].softmax(-1))
    print(f'L{t} visible',keep)
print('Aligned with actual D init and schedule. CPU mask check passed.')
