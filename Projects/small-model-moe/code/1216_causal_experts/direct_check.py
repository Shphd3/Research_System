"""Compare a deliberately redundant plain-Top-2 control and its exact implementation."""
import csv
import json
import shutil
import torch
import numpy as np
from util import ROOT,HERE,seal,sha
from confirm import restore
from real_results import dump,verify


def trajectory(p):
    rows=[json.loads(t) for t in (p/'curve.jsonl').read_text().splitlines()]
    return [[z[k] for k in ('step','tokens','lr','train_nll','total_loss','max_grad')] for z in rows]


@torch.inference_mode()
def run():
    src=ROOT/'remote/f13/results/train'
    data=ROOT/'text'
    verify(data)
    assert json.load(open(src.parents[1]/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    ref=json.load(open(src/'manifest.json'))['files']
    rows=[]
    words=np.load(data/'dev.npy')[:32]
    xy=torch.tensor(words.astype('int64'),device='cuda')
    x,y=xy[:,:-1],xy[:,1:]
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    budget={r['arm']:r for r in csv.DictReader(open(ROOT/'f13_cost/budget.csv'))}
    for groups in [32,88,176]:
        pat='s2806_risk_all_10_aligned_grouped_'+str(groups)+'_{}_plain_bal_soft_assoc_select_both_center_8_128_gridpast1'
        a,b=(src/pat.format(s) for s in ('top','mpdirect100raw'))
        info=[]
        for p in [a,b]:
            for key in ['curve.jsonl','dev.npz','final.pt','metrics.json']:
                assert sha(p/key)==ref[p.name+'/'+key]
            t=json.load(open(p/'metrics.json'))
            assert t['params']==int(budget[t['model']['arm']]['total'])
            info.append(t)
        for field in ['params','budget','trunk_sha256','stream_sha256','head_sha256','expert_sha256','router_start_sha256']:
            assert info[0][field]==info[1][field]
        ma,mb=map(restore,(a,b))
        A,B=ma.state_dict(),mb.state_dict()
        assert A.keys()==B.keys()
        eq=[k for k in A if torch.equal(A[k],B[k])]
        p0=trajectory(a);p1=trajectory(b)
        assert len(p0)==len(p1) and p0[-1][1]==52650496
        same=sum(s==t for s,t in zip(p0,p1))
        with np.load(a/'dev.npz') as l,np.load(b/'dev.npz') as r:
            assert set(l)==set(r)
            stable=all(np.array_equal(l[k],r[k],equal_nan=True) if l[k].dtype.kind=='f' else
                       np.array_equal(l[k],r[k]) for k in l)
        with torch.autocast('cuda',torch.bfloat16):
            arcs=[m.predict(x) for m in [ma,mb]]
        Y=[m.target(z,x,y) for z,m in zip(arcs,[ma,mb])]
        P=[m.distribution(z,x) for z,m in zip(arcs,[ma,mb])]
        for z,w in zip(P,Y):
            torch.testing.assert_close(z.sum(-1),torch.ones_like(w),atol=3e-5,rtol=1e-5)
            torch.testing.assert_close(z.gather(-1,y[...,None])[...,0],w.exp(),atol=1e-6,rtol=1e-5)
        stats=[budget[p['model']['arm']] for p in info]
        row=dict(groups=groups,state=len(A),equal_tensors=len(eq),trajectory=len(p0),equal_steps=same,
           dev_equal=stable,all_probabilities=P[0].numel(),prob_equal=int((P[0]==P[1]).sum()),
           max_abs=float((P[0]-P[1]).abs().max()),max_label=float((Y[0]-Y[1]).abs().max()),
           savings=float(stats[1]['active_train_mac'])-float(stats[0]['active_train_mac']),
           seconds_top=stats[0]['train_seconds'],seconds_direct=stats[1]['train_seconds'])
        print(row,flush=True)
        rows.append(row)
    out=ROOT/'a20_direct'
    out.mkdir()
    shutil.copy(__file__,out)
    dump(out/'direct.csv',rows)
    seal(out,dict(source=sha(src/'manifest.json'),inputs=sha(ROOT/'checks/a20_inputs.json'),cases=8192))


if __name__=='__main__':run()

