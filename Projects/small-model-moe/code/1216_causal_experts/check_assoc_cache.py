"""A12. Validate a frozen trained checkpoint on the complete distributions of real sequences."""
from util import ROOT,HERE,save,seal,sha,np,json,Path
from transfer import create
from stream import Decoder
from sparse_dispatch import enable_sparse
import torch,sys,time,statistics,shutil


def prepare(stage,seed,arm,data):
    root=ROOT/'remote'/stage
    d=root/'results/train'
    name=f's{seed}_{arm}'
    p=d/name
    actual=sha(p/'final.pt')
    met=json.load(open(p/'metrics.json'))
    assert actual==met['checkpoint']['sha256']==json.load(open(d/'manifest.json'))['files'][name+'/final.pt']
    ck=torch.load(p/'final.pt',map_location='cpu',weights_only=False)
    assert ck['config']['dataset_sha256']==sha(data/'manifest.json')
    assert ck['tokens']==met['budget']==met['tensorboard']['last_token']
    model=create(**ck['config']['arch'])
    model.load_state_dict(ck['model'],strict=True);model.eval()
    assert model.assoc_experts==8
    x=torch.tensor(np.load(data/'dev.npy')[:8,:-1].astype(np.int64))
    assert x.shape==(8,256)
    return model,x,actual


def once(model,x,edit,sparse):
    _,rev,info=model.traces(x,disable=[] if edit else ['study'])
    truth=model.distribution(rev,x)
    if sparse:enable_sparse(model)
    dec=Decoder(model,len(x),edit=edit)
    parts={k:[] for k in ['queries','keys','values','r']} if edit else {}
    pred=[]
    for t in range(x.size(1)):
        p=dec.step(x[:,t])[0]
        assert p.shape==truth[:,t].shape and (p.sum(1)-1).abs().max()<2.e-5
        pred.append(p.clone())
        for k in parts:
            a=getattr(dec,'assoc_'+k if k!='r' else 'study_gate')
            parts[k].append(a.clone())
    out=torch.stack(pred,1)
    tv=(out-truth).abs().sum(-1)*.5
    gap=abs(out-truth).amax(-1)
    changes=truth.argmax(-1)!=out.argmax(-1)
    summary=dict(edit=edit,sparse=sparse,n=tv.numel(),mean_tv=float(tv.mean()),max_tv=float(tv.max()),
                 max_probability_difference=float(gap.max()),changes=int(changes.sum()),
                 differences_over_threshold=int((gap>.0002).sum()),cache_bytes=dec.cache_bytes()//len(x))
    for k,a in parts.items():
        q=torch.stack(a,1);assert q.shape==info[k].shape and torch.isfinite(q).all()
        summary[k+'_max']=float((q-info[k]).abs().max())
        if k=='queries':
            summary['queries_changed']=int((q.argmax(-1)!=info[k].argmax(-1)).sum())
    dec.reset()
    torch.testing.assert_close(dec.step(x[:,0])[0],pred[0],rtol=1.e-5,atol=1.e-6)
    print(json.dumps(summary),flush=True)
    return summary,dict(max_prob=gap.numpy(),tv=tv.numpy(),changed=changes.numpy())


def bench(m,x):
    x=x[:1,:128]
    def test(use):
        begin=time.perf_counter();p=0;cpu=time.process_time()
        if use:d=Decoder(m,1)
        for t in range(x.shape[1]):
            p=d.step(x[:,t])[0] if use else m.distribution(m.predict(x[:,:t+1]),x[:,:t+1],x.new_tensor([t]))[:,0]
        return dict(seconds=time.perf_counter()-begin,cpu_seconds=time.process_time()-cpu,top=int(p.argmax()))
    a=test(False);b=test(True)
    assert a['top']==b['top']
    rec=[]
    for i in range(3):
        for k in ([False,True] if i%2==0 else [True,False]):rec.append(dict(round=i,cache=k,**test(k)))
    print('timings',rec,flush=True)
    return rec


@torch.inference_mode()
def main(stage,seed,arm,key):
    torch.set_num_threads(1)
    data=ROOT/'text'
    dest=ROOT/key
    dest.mkdir()
    shutil.copy(__file__,dest)
    shutil.copy(sys.modules['stream'].__file__,dest)
    vals=[]
    for i,(edit,sparse) in enumerate([(True,False),(False,False),(True,True),(False,True)]):
        m,x,checkpoint=prepare(stage,seed,arm,data)
        summary,raw=once(m,x,edit,sparse)
        vals.append(summary)
        np.savez(dest/f'scores_{i}.npz',**raw)
        if i==0:save(dest/'timing.json',bench(m,x))
    save(dest/'full.json',vals)
    seal(dest,dict(checkpoint=checkpoint,dataset=sha(data/'manifest.json'),name=arm,seed=seed,stage=stage,
                   accepted=all(r['max_probability_difference']<=.0002 for r in vals)))

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])

