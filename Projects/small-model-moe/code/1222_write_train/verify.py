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
for arm,expected in [('l8',[1,4,7,8]),('l5',[1,4,5,7])]:
    cfg=tr.model_config(src,arch,arm)
    assert cfg==dict(cfg0,kv_refresh_loops=expected)
    torch.manual_seed(42)
    m=tr.build_model(arch,cfg)
    assert tr.single.parameter_digest(m)==sm['initial_model_sha256']
    assert sorted(m.ref_set)==expected and [g.out_features for g in m.slot_gates]==[8,12,16,20]
    assert sum(a.numel() for a in m.parameters())==291350366
    print(arm,'match init, first data, 291350366 params, 11 saves, writes',[0]+sorted(m.ref_set),flush=True)
    del m
