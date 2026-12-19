"""Locate the one disagreement in the FP32 replay and evaluate both paths in FP64."""
from pathlib import Path
import sys,os,json,subprocess,shutil,hashlib

def generate(base,stage,seed,arm,decoder,orig):
    base=Path(base)
    dest=base/(orig+'_precision')
    dest.mkdir()
    shutil.copy(__file__,dest)
    rel=base/'remote'/stage/'release'
    out={}
    for bits in (32,64):
        d=dest/str(bits);d.mkdir()
        for name in ('model.py','expert.py','associative.py','fair_layers.py','study.py','stream.py'):
            src=(rel if name!='stream.py' else Path(decoder))/name
            s=src.read_text()
            if bits==64:s=s.replace('.float()', '.double()').replace('torch.float32','torch.float64')
            (d/name).write_text(s)
        shutil.copy(__file__,d)
        subprocess.run([sys.executable,'-u',Path(__file__).name,'run',str(base),stage,str(seed),arm,str(bits),orig],cwd=d,check=True)
        out[bits]=json.load(open(d/'precision.json'))
    assert out[64]['max']<1.e-11 and out[64]['changes']==0 and out[64]['ffn_different']==0
    from util import seal
    seal(dest,dict(stage=stage,seed=int(seed),mode="float and double parallel vs incremental",source=orig))

def test(base,stage,seed,arm,bits,orig):
    import torch
    import numpy as np
    from associative import Associative
    from fair_layers import FairLayers
    from stream import Decoder
    from tokenizers import Tokenizer
    base=Path(base)
    train=base/'remote'/stage/'results/train'
    name=f's{seed}_{arm}';file=train/name/'final.pt'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.load(open(train/'manifest.json'))['files'][name+'/final.pt']
    record=torch.load(file,map_location='cpu',weights_only=False)
    cfg=dict(record['config']['arch'])
    assert arm.startswith('risk_all_10_aligned_fair_top_plain_bal_assoc_')
    cfg['arm']=arm.split('bal_',1)[1]
    class Restored(FairLayers,Associative):pass
    m=Restored(**cfg)
    m.install_fair(style='top',feature='plain',balance='bal')
    m.head_arm=cfg['arm'];m.arm=arm.removeprefix('risk_all_10_')
    m.load_state_dict(record['model']);m.eval()
    if bits=='64':m.double()
    m.fair_watch=True
    x=torch.tensor(np.load(base/'text/dev.npy')[:8,:-1].astype(np.int64))
    idx=np.load(base/orig/'scores_0.npz')['changed']
    assert idx.shape==tuple(x.shape)
    tok=Tokenizer.from_file(str(base/'text/tokenizer.json'))
    with torch.inference_mode():
        out=m.distribution(m.predict(x),x)
        masks=[r['mask'].clone() for r in m.fair_trace]
        assert len(masks)==2
        m.fair_watch=False
        dec=Decoder(m,len(x))
        step=[];bad=[]
        for j in range(x.shape[1]):
            step.append(dec.step(x[:,j])[0].clone())
            for l,layer in enumerate(m.intra_layers):
                mask=dec.last_ffn_routes[layer]['mask'].view(len(x),4)
                dif=(mask!=masks[l][:,j]).any(-1)
                if dif.any():bad.append([j,l,torch.where(dif)[0].tolist()])
        ref=torch.stack(step,1)
        change=ref.argmax(-1)!=out.argmax(-1)
        cases=[]
        for i,j in zip(*np.where(idx|change.cpu().numpy())):
            ids=out[i,j].topk(2).indices
            cases.append(dict(doc=int(i),position=int(j),ids=ids.tolist(),labels=[tok.decode([k]) for k in ids.tolist()],
                              batch=out[i,j,ids].tolist(),stream=ref[i,j,ids].tolist(),difference=float((ref[i,j]-out[i,j]).abs().max())))
        obj=dict(bits=bits,max=float((ref-out).abs().max()),changes=int(change.sum()),ffn_different=len(bad),
                 ffn=bad,cases=cases)
        print(json.dumps(obj,ensure_ascii=False),flush=True)
        Path('precision.json').write_text(json.dumps(obj,indent=2))
        if bits=='32':assert np.array_equal(change.cpu().numpy(),idx)

if __name__=='__main__':
    if sys.argv[1]=='run':test(*sys.argv[2:])
    else:generate(*sys.argv[1:])

