"""Test released weights on real data, close to score ties; report any mask discontinuities."""
from util import *
import torch,sys
from transfer import create
from stream import Decoder
from sparse_dispatch import enable_sparse

@torch.inference_mode()
def trial(path,dataset,edit=True,sparse=False):
    k=path.name
    sha0=sha(path/'final.pt')
    assert sha0==json.load(open(path.parent/'manifest.json'))['files'][k+'/final.pt']
    cp=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    assert sha0==json.load(open(path/'metrics.json'))['checkpoint']['sha256']
    assert cp['config']['dataset_sha256']==sha(ROOT/dataset/'manifest.json')
    m=create(**cp['config']['arch'])
    m.load_state_dict(cp['model'],strict=True)
    m.eval()
    x=torch.tensor(np.load(ROOT/dataset/'dev.npy')[:8,:-1].astype(np.int64))
    flags=[] if edit else ['study']
    _,rev,tr=m.traces(x,disable=flags)
    # Answer at every position, including the last.
    truth=m.distribution(rev,x)
    if sparse:enable_sparse(m)
    d=Decoder(m,len(x),edit=edit)
    seq=[];activation=[];state=[];gain=[];gate=[]
    for i in range(x.size(1)):
        probs=d.step(x[:,i])[0]
        assert (probs.sum(1)-1).abs().max()<2.e-5
        seq.append(probs)
        if edit:
            activation.append(d.feature_values.clone());state.append(d.feature_state.clone())
            gain.append(d.feature_gain.clone());gate.append(d.study_gate.clone())
    out=torch.stack(seq,1)
    tv=(truth-out).abs().sum(-1)*.5
    err=dict(key=k,checkpoint=sha0,edit=edit,sparse=sparse,positions=tv.numel(),
             cache_per_item=int(d.cache_bytes()/len(x)),max=float((truth-out).abs().max()),
             mean_tv=float(tv.mean()),max_tv=float(tv.max()),changed=int((truth.argmax(-1)!=out.argmax(-1)).sum()))
    if edit:
        for name,z in [('features',activation),('gain',gain),('u',state),('r',gate)]:
            v=torch.stack(z,1)
            err[name+'_max']=float((v-tr[name]).abs().max())
            if name=='features':err['support_diff']=int(((v>0)!=(tr[name]>0)).any(-1).sum())
    d.reset()
    torch.testing.assert_close(d.step(x[:,0])[0],seq[0],rtol=1e-5,atol=1e-6)
    print(json.dumps(err),flush=True)
    return err

if __name__=='__main__':
    torch.set_num_threads(1)
    real=ROOT/'remote/r15/results/train/s2771_risk_all_10_feature_gatep_both_top32_256_128_gridpast1'
    synth=ROOT/'s22_w51/s2051_risk_all_10_aligned_grouped_32_top_plain_bal_soft_feature_gatep_both_top32_256_128_gridpast1'
    for edit in (True,False):trial(real,'text',edit)
    for sparse in (True,False):trial(synth,'corpus_badge51',True,sparse)

