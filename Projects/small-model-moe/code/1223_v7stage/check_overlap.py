"""Read cached H19 MMLU tensors and check actual and mismatched pairs. No model run."""
from pathlib import Path
import sys,csv, json
import numpy as np
from scipy.stats import spearmanr
b,e=map(Path,sys.argv[1:])
s=b/'1222_stage_write'
obs=list(csv.DictReader((e/'1222_stage_write/per_doc.csv').open()))
for pane,n,t in [('m32',512,32), ('m24',256,24)]:
    paths=sorted(s.glob(pane+'_proj*.npz'),key=lambda p:int(p.stem.split('proj')[1]))
    us={}
    for layer in [1,2]:
        k=np.concatenate([np.load(file)['basis_K'+str(layer)] for file in paths]).astype('float64')
        assert k.shape==(n,4,t,128)
        us[layer]=np.linalg.svd(k,full_matrices=False)[2][...,:8,:]
    ix=np.arange(n)
    subject=(ix//2)%16
    alt=(ix//32*32+1-ix%2)[:,None]+np.arange(16)*2
    assert np.all(subject[alt]==np.arange(16))
    same=subject[:,None]==np.arange(16)
    group=subject[:,None]//4==np.arange(16)//4
    def ov(u,v):
        return np.square(u @ v.swapaxes(-1,-2)).sum((-1,-2)).mean(1)/8
    for first,second in [(1,1),(2,2),(1,2)]:
        u=us[first];v=us[second]
        cross=np.stack([ov(u[alt[:,a]],v) for a in range(16)],axis=1)
        controls=[cross[m].reshape(n,-1).mean(1) for m in [same,group&~same,~group]]
        own=ov(u,v)
        print(pane,first,second,'sameQ/sameSubject/sameGroup/crossGroup, %',*[round(100*x.mean(),3) for x in [own]+controls])
        if first==second: continue
        rows=[r for r in obs if r['panel']==pane and int(r['layer'])==2]
        assert [int(x['slot']) for x in rows]==list(range(n))
        assert np.allclose(own,[float(x['overlap']) for x in rows])
        print('rho vs dNLL, KL',*[round(float(spearmanr(own,[float(x[f]) for x in rows]).statistic),4) for f in ['delta','kl']])
        print('mean dNLL',np.mean([float(x['delta']) for x in rows]))
        d=(controls[0]-controls[1]).reshape(n//32,16,2).mean((0,2))
        print('positive subjects',sum(d>0),'of',len(d))
        print('excess over cross vs dNLL',spearmanr(own-controls[2],[float(x['delta']) for x in rows]).statistic)

# Verify the early, already observed same-budget validation rows in the training logs.
scores=[]
for arm,root in [('base',b/'1220_pair/d384'), ('l5',b/'1222_write_train'), ('l8',b/'1222_write_train')]:
    folder=root/('run_'+arm)
    config=json.loads((folder/'config.json').read_text())
    smoke=json.loads((folder/'smoke.json').read_text())
    if arm=='base': ref=config; start=smoke
    assert config['model']==dict(ref['model'],kv_refresh_loops=config['model']['kv_refresh_loops'])
    assert config['data_sha256']==ref['data_sha256']
    assert all(smoke[key]==start[key] for key in ('initial_model_sha256','input_sha256'))
    values={}
    for path in (folder/arm).glob('*.jsonl'):
        for line in path.open():
            if '"event": "eval"' not in line:continue
            ev=json.loads(line)
            step=ev['step']
            if step>6000:continue
            assert ev['eval_targets']==1047552 and ev['tokens_seen']==step*130944
            values[step]=ev['loss']
    scores.append(values)
print('step,base_L2,L5,L8')
for step in [250,*range(500,6001,500)]:
    print(step,*[q[step] for q in scores],sep=',')
