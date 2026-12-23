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
expected=[1,4,7]
cfg=tr.model_config(src,arch,'stage')
assert cfg==dict(cfg0,kv_refresh_loops=expected)
torch.manual_seed(42)
m=tr.build_model(arch,cfg)
assert sorted(m.ref_set)==expected and [g.out_features for g in m.slot_gates]==[8,12,16]
n=sum(a.numel() for a in m.parameters())
assert n==291350366-7700,n
print('stage match init, first data, 11 saves, writes',[0]+sorted(m.ref_set),'params',n,flush=True)
print('base_init',sm['initial_model_sha256'])
print('stage_init',tr.single.parameter_digest(m))
print('data_first',sm['input_sha256'])

writes=[0]+sorted(m.ref_set)
readers=[max(i for i in writes if i<=t) for t in range(10)]
assert readers==[0,1,1,1,4,4,4,7,7,7]
print('source per reader',readers)
print('V history per write',[writes[:i+1] for i in range(len(writes))])
