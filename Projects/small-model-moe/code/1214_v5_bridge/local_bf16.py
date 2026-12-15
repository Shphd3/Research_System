"""Identical estimands with rank bases refit from replay-native weight-Jacobian rows."""
import local_native
from local_native import *
from replay import grams_for
def refit(e,dirs,idx,z):
    bases={};audit={};raw={}
    for src in ['copy','qa']:
        jj=idx[src];bases[src]={}
        # One block at a time to bound live workspace. The fitted 8D coordinates stay in FP32.
        for b in 'QKV':
            gg=torch.empty(len(jj),e.dims[b],device='cuda')
            for i in range(0,len(jj),4):
                _,g=e.lossgrad(jj[i:i+4,None],e.empty(b,4))
                gg[i:i+4].copy_(g[b])
                del g
            H=gg@gg.T
            K=z[b][np.ix_(jj,jj)]
            diff=float(np.linalg.norm(H.cpu().numpy()-K)/np.linalg.norm(K))
            a,v=torch.linalg.eigh(H.double())
            U=(v[:,-8:]/a[-8:].sqrt()[None]).T.float()@gg
            err=float((U@U.T-torch.eye(8,device='cuda')).abs().max())
            assert err<.005,err
            bases[src][b]=U
            raw[src+'_'+b]=H.cpu().numpy()
            audit[src+'_'+b]=dict(error=err,raw_relative_difference=diff)
            note(src,b,err,diff)
            del gg;torch.cuda.empty_cache()
    dump(dirs/'basis.json',audit)
    np.savez_compressed(dirs/'refit.npz',**raw)
    return bases
if __name__=='__main__':
    local_native.makebasis=refit
    collect('qwen8','local2')
