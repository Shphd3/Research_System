from pathlib import Path
import os,sys,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
O=Path(os.environ['SW_OUT'])
def basis(x):
    z=x.astype('f8')
    if z.shape[2]<128:
        return np.linalg.svd(z,full_matrices=False)[2][...,:8,:]
    v=np.linalg.eigh(z.swapaxes(-2,-1)@z)[1]
    return v[...,-8:].swapaxes(-1,-2)
def part(file):
    b={}
    with np.load(file) as z:
        for k in z.files:b[k[6:]]=basis(z[k])
    result={}
    for typ in 'KVF':
        for t in range(2,10):
            for stage,j in [('adj',t-1),('anchor',{2:1,3:2,4:2,5:4,6:4,7:4,8:7,9:7}[t])]:
                m=b[typ+str(t)]@b[typ+str(j)].swapaxes(-2,-1)
                result[stage+typ+str(t)]=np.square(m).sum((-1,-2))/8
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for panel in sys.argv[1:]:
            start=time.monotonic()
            while not (O/(panel+'_raw.npz')).exists():
                if time.monotonic()-start>720:raise TimeoutError(panel)
                time.sleep(3)
            chunks=list(pool.map(part,sorted(O.glob(panel+'_proj*.npz'),key=lambda p:int(p.stem.split('proj')[1]))))
            z={k:np.concatenate([item[k] for item in chunks]) for k in chunks[0]}
            assert all(np.isfinite(m).all() and m.max()<1.000001 and m.min()>=0 for m in z.values())
            assert len(z['adjK3'])==len(np.load(O/(panel+'.npz'))['ids'])
            np.savez(O/(panel+'_geo.npz'),**z)
            print(panel,round(time.monotonic()-start,1),[round(100*z['adjK'+str(i)].mean(),2) for i in range(2,10)],flush=True)
