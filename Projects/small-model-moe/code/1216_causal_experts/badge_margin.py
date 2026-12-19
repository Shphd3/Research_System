"""A6 label-free partial gain transfers, followed by an exact additive answer-margin audit."""
from util import *
import torch,sys
from collections import defaultdict
from badge_audit import reverse_query
from confirm import restore
from real_results import verify,dump
from feature_margin import payload,margin,strength
READ='risk_all_10_feature_gatep_both_{}_256_128_gridpast1'
COUNTS=(1,2,4,8,16,32)

@torch.inference_mode()
def observe(m,x,alt,y,other,rng):
    assert x.shape[1]==34 and (x==alt).logical_not().sum()==len(x)
    assert x.ne(y[:,None]).all() and x.ne(other[:,None]).all()
    common,actual,a=m.traces(x)
    _,_,b=m.traces(alt)
    r=a['r'][:,-1];g=a['gain'][:,-1]
    u=a['u'][:,-1]
    v,w,base,feat,z0,z1,dz=payload(m,u,r,g,b['r'][:,-1],b['gain'][:,-1])
    public=common[0][:,-1]
    pi=common[1][:,-1,0]
    addr=torch.zeros_like(public)
    addr.scatter_add_(1,x,(common[2][:,:,-1]*common[1][:,-1,1:,None]).sum(1))
    def swap(signal):
        logp=(public+signal@m.study_u.T).log_softmax(-1)
        return (pi[:,None]*logp.exp()+addr).argmax(-1),logp
    raw,s=swap(v);both,t=swap(w)
    torch.testing.assert_close(actual[0][:,-1],s,atol=6.e-5,rtol=2.e-5)
    direct=m.distribution(actual,x,x.new_full((len(x),),33))[:,0]
    assert torch.equal(raw,direct.argmax(-1))
    columns,codes=margin(m,base,dz,y,other)
    i=torch.arange(len(y),device=x.device)
    prior=s[i,other]-s[i,y];end=t[i,other]-t[i,y]
    err=(end-prior-columns.sum(-1)-codes.sum(-1)).abs()
    assert err.max()<2.e-4,float(err.max())
    data=dict(raw=raw,both=both,block=swap(v+base)[0],gain=swap(v+feat)[0],y=y,other=other,
              prior=prior,end=end,col=columns.sum(-1),code=codes.sum(-1),err=err)
    active=z0>0
    assert not torch.any((~active)&(dz!=0))
    ranks=strength(m,dz).argsort(-1,descending=True)
    random_order=torch.rand(dz.shape,device=x.device,generator=rng).masked_fill(~active,-1).argsort(-1,descending=True)
    data.update(active=active.sum(-1))
    for mode,order in [('top',ranks),('random',random_order)]:
        for k in COUNTS:
            chosen=order[:,:k]
            partial=torch.zeros_like(dz).scatter(1,chosen,dz.gather(1,chosen))
            switched=swap(v+base+partial@m.feature_out.weight.T)[0]
            if k==32 and m.feature_mode=='top32':
                assert torch.equal(switched,both)
            data[mode+str(k)]=switched
    return data

def summarize(x,w,label,bf16):
    n=len(x['y'])
    joint=(x['both']==x['other'])&(x['block']!=x['other'])&(x['gain']!=x['other'])
    row=dict(world=w,arm=label,n=n,pairs=n//2,bf16_different=int((x['raw']!=bf16).sum()),max_error=float(x['err'].max()),
             joint=int(joint.sum()),both_right=int((x['both']==x['other']).sum()),active=float(x['active'].mean()))
    for pred in ['raw','block','gain','both']+[kind+str(k) for kind in ('top','random')for k in COUNTS]:
        correct=x[pred]==x['y' if pred=='raw' else 'other']
        row[pred]=int(correct.reshape(-1,2).all(1).sum())
    for k in ['prior','end','col','code']:
        row[k+'_sum']=float(x[k][joint].sum(dtype=np.float64))
        row[k+'_all']=float(x[k].sum(dtype=np.float64))
    row['joint_positive']=int((joint&(x['col']>0)&(x['code']>0)).sum())
    return row

def run(dst_tag,lo=51,nworlds=8):
    dst=ROOT/dst_tag;dst.mkdir()
    for name in ('feature_margin','badge_margin','badge_audit','feature_memory'):
        shutil.copy(HERE/(name+'.py'),dst)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    refs={}
    rows=[]
    for w in range(lo,lo+nworlds):
        source=ROOT/f'corpus_badge{w}'
        train=ROOT/f's22_w{w}'
        audit=ROOT/(train.name+'_eval_badge')
        for f in (source,train,audit):refs[f.name]=sha(f/'manifest.json')
        assert verify(audit)['parent']==refs[train.name]
        orig=verify(source)
        seq=torch.from_numpy(np.load(source/'eval.npy').astype(np.int64)).cuda()
        meta=torch.from_numpy(np.load(source/'eval_meta.npy').astype(np.int64)).cuda()
        special=meta[:,0]!=0
        assert torch.equal(special[::2],special[1::2]) and special.sum()==8192
        eval_rows=seq[special]
        flip=reverse_query(eval_rows,meta[special],source)
        for variant in ['top32','relu']:
            key=f's{w+2000}_'+READ.format(variant)
            folder=train/key
            assert sha(folder/'final.pt')==json.load(open(train/'manifest.json'))['files'][key+'/final.pt']
            m=restore(folder)
            g=torch.Generator(device='cuda').manual_seed(14001+w)
            parts=defaultdict(list)
            for a,b in zip(eval_rows.split(128),flip.split(128)):
                for k,v in observe(m,a[:,:34],b[:,:34],a[:,34],b[:,34],g).items():parts[k].append(v)
            arr={k:torch.cat(v).cpu().numpy()for k,v in parts.items()}
            base=np.load(audit/(key+'_pred.npz'))
            assert np.array_equal(arr['y'],base['answer'][special.cpu().numpy()])
            bf16=base['pred'][special.cpu().numpy()]
            np.savez_compressed(dst/f'{variant}_{w}.npz',**arr)
            rows.append(summarize(arr,w,variant,bf16))
            print(w,variant,rows[-1]['both'],rows[-1]['joint'],rows[-1]['max_error'],flush=True)
    dump(dst/'worlds.csv',rows)
    summary=[]
    for label in ['top32','relu']:
        all_v=[v for v in rows if v['arm']==label]
        rec=dict(arm=label,worlds=len(all_v))
        for key in all_v[0]:
            if key in ('arm','world'):continue
            vals=[v[key] for v in all_v]
            rec[key]=max(vals) if key=='max_error' else float(np.mean(vals)) if key=='active' else sum(vals)
        summary.append(rec)
    dump(dst/'summary.csv',summary)
    seal(dst,dict(measure='frozen FP32 manipulation of the final gain and four block gates',source=refs))
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))

