"""Read exact double-precision pre-RoPE covariance matrices saved by measure.py."""
from inputs import ROOT
from rankstats import effective_rank
import json, numpy as np, torch, sys, time

def main(folder):
    rows=json.loads((folder/'sites.json').read_text())
    assert len(rows)==192
    out=[]
    for row in rows:
        path=folder/"cov_{loop}_{layer}_{block}.npy".format(**row)
        C=torch.from_numpy(np.load(path))
        assert C.shape==(2048,2048) and C.dtype==torch.float64
        s=torch.linalg.eigvalsh(C).numpy()[::-1].copy()
        assert np.isclose(float(C.diag().sum()),s.sum(),rtol=1e-10)
        k90=int(np.searchsorted(s.cumsum(),s.sum()*.9)+1)
        out.append(dict(**row,erank=effective_rank(s),k90=k90,trace=float(s.sum())))
        if len(out)%24==0:print('spectra',len(out),time.strftime('%T'),flush=True)
    (folder/'kv.json').write_text(json.dumps(out,allow_nan=False,indent=2))
if __name__=='__main__':main(ROOT/sys.argv[1])
