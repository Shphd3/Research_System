from data import *
import math
def run():
    from engine import Engine,headsets,torch
    with torch.inference_mode():
        e=Engine('qwen06');p=content(OUT/'proof_panel.jsonl')
        heads={tuple(h) for c in p for h in headsets(e.r,c['family'])[0]}
        basis={}
        for l,h in sorted(heads):
            _,_,_,(u,q)=e.circuit.bases(l,h)
            rank=math.ceil(.3*u.shape[1])
            for k,b in [('top',u),('random',q)]:basis[f'L{l}_H{h}_{k}']=b[:,:rank].cpu().numpy()
        np.savez(OUT/'qwen06_replayed_ov_top30.npz',**basis)
    manifest=json.loads((OUT/'input_sha256.json').read_text())
    for model,path in BASE.items():
        for f in [path/'config.json',path/'tokenizer.json',*sorted(path.glob('*.safetensors'))]:
            if f.is_file():manifest[str(f)]=sha(f)
    for name in ('head_assignments.jsonl','proofwriter_verified.jsonl','joint_head_raw.csv','spectral_patches.csv','joint_head_bootstrap.csv','spectral_bootstrap.csv'):
        manifest[str(OLD/name)]=sha(OLD/name)
    for name in ('proof_panel.jsonl','natural_panel.jsonl','qwen06_replayed_ov_top30.npz'):
        manifest[str(OUT/name)]=sha(OUT/name)
    (OUT/'input_sha256.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run()
