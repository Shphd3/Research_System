"""After the planned replication, equate movement across partitions too."""
import os
from pathlib import Path
import spectrum,spec_stats,inspect
def run():
    src=inspect.getsource(spectrum.evaluate)
    src=src.replace("    for i,(a,b) in enumerate(pairs[:1] if pilot else pairs):", """    selected=pairs[:1] if pilot else pairs
    def endpoints(a,b):
        dirs=[B[:,:,z] for z in [a,b]]
        lens=[prefix_norm(k@d)[:,:,-32:] for d in dirs]
        ds=[project(raw,d)*(torch.minimum(*lens)/w.clamp_min(1e-12)).repeat_interleave(2,1)[...,None] for d,w in zip(dirs,lens)]
        return torch.minimum(*[tv(raw-u) for u in ds])
    common=torch.stack([endpoints(a,b) for a,b in selected]).amin(0)
    for i,(a,b) in enumerate(selected):""")
    assert src.count('target=torch.minimum(*mv)')==1
    src=src.replace('target=torch.minimum(*mv)','target=common')
    main=inspect.getsource(spectrum.main).replace('contrast.npz','common_tv.npz')
    scope=vars(spectrum).copy()
    exec(src,scope);exec(main,scope);scope['main']()
    import numpy as np
    a=np.load(scope['O']/'common_tv.npz')
    assert all(np.max(abs(a['tv0']-a[f'tv{i}']))==0 for i in range(35))
    assert np.max(np.abs(a['ref']-np.load(scope['O']/'contrast.npz')['ref']))<1e-5
def stats():
    src=inspect.getsource(spec_stats.analyze).replace('contrast.npz','common_tv.npz').replace('spec_estimates.csv','common_estimates.csv').replace("write('spec_bins.csv',cnt)",'')
    scope=vars(spec_stats).copy();exec(src,scope);scope['analyze']()
if __name__=='__main__':run();stats()
