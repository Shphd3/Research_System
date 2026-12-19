"""Check scatter reduction order independently of routing, using fixed frozen parts."""
import torch
import numpy as np
import shutil
from util import ROOT,sha,seal
from confirm import restore
from real_results import dump,verify


@torch.inference_mode()
def run():
    origin=ROOT/'a20_direct'
    verify(origin)
    words=np.load(ROOT/'text/dev.npy')[:32]
    x=torch.tensor(words[:,:-1].astype('int64'),device='cuda')
    rows=[]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    for group in (176,88,32):
        names=[ROOT/'remote/f13/results/train'/f's2806_risk_all_10_aligned_grouped_{group}_{mode}_plain_bal_soft_assoc_select_both_center_8_128_gridpast1'
                 for mode in ('top','mpdirect100raw')]
        a,b=map(restore,names)
        with torch.autocast('cuda',torch.bfloat16):
            left,right=a.predict(x),b.predict(x)
        deltas=[float((v-z).abs().max()) for v,z in zip(left,right)]
        def cpu(m,parts):return m.distribution(tuple(t.cpu() for t in parts),x.cpu())
        p=cpu(a,left)
        q=cpu(b,right)
        r=a.distribution(left,x)
        z=a.distribution(left,x)
        row=dict(group=group,vocab=deltas[0],mix=deltas[1],address=deltas[2],
                 cpu_diff=int((p!=q).sum()),cpu_max=float((p-q).abs().max()),total=p.numel(),
                 repeat_gpu_diff=int((r!=z).sum()),repeat_gpu_max=float((r-z).abs().max()))
        rows.append(row)
        print(row,flush=True)
    d=ROOT/'a20_replay'
    d.mkdir()
    shutil.copy(__file__,d)
    dump(d/'replay.csv',rows)
    seal(d,dict(previous=sha(origin/'manifest.json'),assets=sha(ROOT/'checks/a20_inputs.json')))


if __name__=='__main__':run()

