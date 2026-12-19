"""A13. Prefix-only features for the unseen-mass decision. Labels and frequencies are for scoring."""
from util import ROOT,HERE,sha,seal,save,np,json,Path,shutil
from confirm import restore
from real_results import verify
import torch,sys
from torch.nn import functional as F
PLAN=[
  [
    "risk_all_10_aligned_fair_top_plain_aux_wider1504",
    "risk_all_10_aligned_fair_top_plain_bal_wider1504",
    "risk_all_10_aligned_fair_top_plain_bal_operator_gated_both_unit_4_128_gridpast1",
    "risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_center_8_128_gridpast1"
  ],
  [
    "risk_all_10_aligned_fair_top_plain_bal_dense",
    "risk_all_10_aligned_fair_top_plain_bal_gridpast1",
    "risk_all_10_aligned_fair_top_plain_bal_study_select_1_144_gridpast1",
    "risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_raw_8_128_gridpast1",
    "risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_center_8_128_gridpast1"
  ]
]
KEYS=('base_fresh','corrected_fresh','vocab','base_entropy','entropy','max_prob','posterior_fresh','rare_fresh',
      'fresh','low','loss','gold_choice','vocab_loss','last_observed','length','distinct','repeat_max')


@torch.inference_mode()
def scores(m,x,y,bucket):
    with torch.autocast('cuda',torch.bfloat16):
        if hasattr(m,'study_u') or hasattr(m,'operator_a'):base,full,_=m.traces(x)
        else:base=full=m.predict(x)
        loss=-m.target(full,x,y)
    lp,g,a=full
    B,L,V=lp.shape
    positions=torch.arange(L,device=x.device)
    first=x.new_full((B,V),L)
    first.scatter_reduce_(1,x,positions[None].expand_as(x),reduce='amin',include_self=True)
    new=first[:,None,:]>positions[None,:,None]
    fresh=new.gather(-1,y[...,None]).squeeze(-1)
    low=bucket[y]>=2
    prob=lp.exp();old=base[0].exp()
    gate=torch.ones_like(loss) if g is None else g[...,0]
    public_N=(prob*new).sum(-1)
    former=(old*new).sum(-1)
    new_prob=gate*public_N
    rare_prob=(prob*(bucket>=2)*new).sum(-1)*gate
    gold=-lp.gather(-1,y[...,None]).squeeze(-1)
    logchoice=gold+torch.log(rare_prob/gate)
    prior=F.pad(-lp[:,:-1].gather(-1,x[:,1:,None]).squeeze(-1),(1,0))
    fresh_flag=torch.nn.functional.pad(x[:,1:,None]==x[:,None,:-1],(0,0,0,0)).tril().any(-1)
    rep_hist=F.pad(fresh_flag.long().cumsum(-1),(1,0))
    length=positions.expand_as(y).float()+1.
    diff=(loss-gold+torch.log(gate))[fresh]
    assert diff.abs().max()<1.e-5
    assert (new_prob>0).all() and (new_prob<=1.00001).all() and (rare_prob>0).all()
    assert (rare_prob<=new_prob+1.e-6).all()
    # Verify masses from the full pointer-vocabulary mixture, including repeated positions.
    p=m.distribution(full,x)
    assert ((p*new).sum(-1)-new_prob).abs().max()<2.e-6
    assert torch.equal(fresh,~y[:,:,None].eq(x[:,None,:]).tril().any(-1))
    assert torch.equal(rep_hist+V-new.sum(-1),length.long())
    ans=[former,public_N,gate,-(old*base[0]).sum(-1),-(prob*lp).sum(-1),
         prob.amax(-1),new_prob,rare_prob,fresh,low,loss,logchoice,gold,prior,
         length,length-rep_hist,prob.masked_fill(new,0).amax(-1)]
    return torch.stack(ans,-1).float()


def capture(out):
    data=ROOT/'text'
    verify(data)
    x=np.load(data/'dev.npy')
    assert x.shape==(4096,257)
    rows=torch.from_numpy(x.astype(np.int64)).cuda()
    bucket=torch.from_numpy(np.load(data/'groups.npy').astype(np.int64)).cuda()
    out.mkdir(exist_ok=True)
    cfg=dict(source=sha(__file__),data=sha(data/'manifest.json'),prefix_only=list(KEYS))
    if (out/'source.json').exists():assert json.load(open(out/'source.json'))==cfg
    else:save(out/'source.json',cfg)
    shutil.copy(__file__,out)
    print('free/total GB',np.array(torch.cuda.mem_get_info())/1.e9,flush=True)
    meta=[]
    for j,(stage,seed) in enumerate([('f10',2803),('f5b',2785)]):
        root=ROOT/'remote'/stage/'results/train'
        archives=json.load(open(root/'manifest.json'))['files']
        for i,arm in enumerate(PLAN[j]):
            tag=f's{seed}_{arm}'
            path=root/tag
            f=out/f'{stage}_{i}.npy'
            metric=json.load(open(path/'metrics.json'))
            assert metric['model']['arm']==arm and metric['seed']==seed
            sh=metric['checkpoint']['sha256']
            assert archives[tag+'/final.pt']==sh==sha(path/'final.pt')
            assert metric['budget']==metric['tensorboard']['last_token']==52650496
            assert json.load(open(path/'config.json'))['dataset_sha256']==cfg['data']
            meta.append(dict(stage=stage,seed=seed,arm=arm,file=f.name,checkpoint=sh))
            if f.exists():
                assert np.load(f,mmap_mode='r').shape==(4096,256,len(KEYS))
                continue
            model=restore(path)
            b=8 if torch.cuda.mem_get_info()[0]>3.e9 else 4
            parts=[]
            for k,batch in enumerate(rows.split(b)):
                parts.append(scores(model,batch[:,:-1],batch[:,1:],bucket).cpu().numpy())
                if k and k*b%1024==0:print(stage,i,k*b,flush=True)
            z=np.concatenate(parts)
            assert np.isfinite(z).all()
            with open(f.with_suffix('.partial'),'xb') as w:np.save(w,z)
            f.with_suffix('.partial').rename(f)
            print(f.name,sha(f),flush=True)
            del model
    save(out/'models.json',meta)
    seal(out,dict(rows=len(rows),models=len(meta),columns=KEYS))


if __name__=='__main__':capture(ROOT/sys.argv[1])

