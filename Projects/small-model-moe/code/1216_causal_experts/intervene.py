"""Test functional interchange on queries never trained at any rare site.
Only the intervention and scoring read group, item and position annotations.
"""
import sys
import torch
from util import *
from transfer import create
from measure import evaluate,datasets

def choose_donors(meta,source,relation,seed):
    # Choose a different rare depot, a different item and a different template.
    # Donors are drawn from training documents. No answer or color is exposed.
    rng=np.random.default_rng(seed)
    donors=[]
    sites={g:np.flatnonzero((source[:,4]==g)&(source[:,2]>=8)) for g in range(1,5)}
    for row in meta:
        g=row[4]
        new=g if relation=='same' else 1+(g-1+int(rng.integers(1,4)))%4
        while True:
            j=int(rng.choice(sites[new]))
            if all(row[col]!=source[j,col] for col in (2,3,6)):
                donors.append(j);break
    return np.array(donors,dtype=np.int64)

def final_states(m,x,pos):
    p,r=[],[]
    for row,t in zip(x.split(256),pos.split(256)):
        i=torch.arange(len(row),device=x.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=m.encode(row)
            p.append(h[i,t])
            r.append(m.route(row,h,())[i,t] if m.parts else torch.ones((len(row),1),device=x.device))
    return torch.cat(p),torch.cat(r)

@torch.no_grad()
def experiment(path,split='dev',device='cuda',out=None):
    ckp=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    cfg=ckp['config']
    c=cfg['arch']
    m=create(**c);m.load_state_dict(ckp['model']);m.to(device).eval()
    m.trusted_inputs=True
    folder=ROOT/cfg['data']
    pack=datasets(cfg['data'],split,device)
    report={'baseline':evaluate(m,pack,128,output=(out/(path.name+'_pred.npz') if out else None))}
    m.eval()  # evaluate() restores train mode for the training loop.
    x=pack[0][:,:-1];meta=pack[2]
    h,g=final_states(m,x,meta[:,1]-1)
    def read(states,routing):
        if getattr(m,'auxiliary',False) and routing is not None:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw=m.lm_head(states).float()
            return m.correct(raw,states,routing).softmax(-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if routing is not None:
                delta=torch.einsum('br,erd->bed',m.proj(states),m.changes)
                states=states+(routing[:,:,None]*delta).sum(1)
            return m.lm_head(states).float().softmax(-1)
    ref=x[torch.arange(len(x),device=device),meta[:,1]]
    common=read(h,None)
    common_guess=common.argmax(1)
    ordinary=meta[:,0]==0
    changed=meta[:,0]==4
    report['base_high']=float((common_guess[ordinary]==meta[ordinary,5]).float().mean())
    report['base_defaults_hard']=float((common_guess[changed]==meta[changed,5]).float().mean())
    report['base_accuracy_hard']=float((common_guess[changed]==ref[changed]).float().mean())
    if not m.parts:return report
    assert m.kind=='vector' or m.auxiliary
    qmat=h[changed];routing=g[changed];y=ref[changed]
    current=m.coefficients(routing)
    meta_q=meta[changed].cpu().numpy()
    tr=np.load(folder/'train.npy').astype(np.int64);tr_meta=np.load(folder/'train_meta.npy')
    truth=json.load(open(folder/'truth.json'))
    perturbed={}
    targets={}
    donor_indices={}
    for idx,kind in enumerate(['same','other']):
        donor=choose_donors(meta_q,tr_meta,kind,17017+idx)
        donor_indices[kind]=donor
        arr=torch.tensor(tr[donor,:-1],device=device)
        pos=torch.tensor(tr_meta[donor,1]-1,device=device)
        _,weights=final_states(m,arr,pos)
        group=tr_meta[donor,4]
        def_id=np.array(truth['item_default_color'])[meta_q[:,3]]
        expected=np.array(truth['color_vocab_ids'])[np.array(truth['group_color_map'])[group,def_id]]
        targets[kind]=torch.tensor(expected,device=device)
        if kind=='same':assert torch.equal(y,targets[kind])
        else:assert (targets[kind]!=y).all()
        perturbed[kind]=m.coefficients(weights)
        perturbed[kind+'_shape_only']=perturbed[kind]/perturbed[kind].norm(dim=1,keepdim=True).clamp_min(1e-20)*current.norm(dim=1,keepdim=True)
    perturbed['uniform']=current.mean(-1,keepdim=True).expand_as(current)
    perturbed['rotate']=current.roll(1,1)
    perturbed['self']=current
    perturbed['off']=torch.zeros_like(current)
    perturbed['hard_top']=m.coefficients(torch.nn.functional.one_hot(routing.argmax(1),routing.shape[-1]).float())
    if getattr(m,'centered',False):report['reference']=m.reference.tolist()
    report['answers']={}
    data=dict(meta=meta_q,answer=y.cpu().numpy(),gate=routing.cpu().numpy(),base=common_guess[changed].cpu().numpy(),
              base_prob=common[changed].gather(1,meta[changed,5:6]).squeeze(1).cpu().numpy(),
              high_gate=g[ordinary].cpu().numpy(),donor_same=donor_indices['same'],donor_other=donor_indices['other'])
    for k,weights in perturbed.items():
        prob=read(qmat,weights)
        pred=prob.argmax(-1)
        expected=targets['other'] if k.startswith('other') else y
        data[k]=pred.cpu().numpy()
        report['answers'][k]=dict(original=float((pred==y).float().mean()),donor_rule=float((pred==expected).float().mean()),
                                  nll=float(-prob.gather(1,y[:,None]).clamp_min(1e-35).log().mean()))
    data['other_target']=targets['other'].cpu().numpy()
    # Check target-position recomputation against the batched full forward.
    assert abs(report['answers']['self']['original']-report['baseline']['hard_change']['acc'])<=.002
    report['gate_by_rule']=[routing[meta[changed,4]==i].mean(0).cpu().tolist() for i in range(1,5)]
    report['public_gate']=g[ordinary].mean(0).cpu().tolist()
    if out:np.savez(out/(path.name+'_graft.npz'),**data)
    return report

def run(stage,split,arms=None):
    out=ROOT/(stage+'_'+split+'_swap'+os.environ.get('AUDIT_SUFFIX',''))
    out.mkdir()
    for f in ['intervene.py','transfer.py','measure.py','model.py','expert.py','util.py']:
        shutil.copy(HERE/f,out/f)
    info={}
    for p in sorted((ROOT/stage).glob('s*/final.pt')):
        arm=p.parent.name.split('_',1)[1]
        if arms and arm not in arms:continue
        r=experiment(p.parent,split=split,out=out);info[arm]=r
        s=r.get('answers',{})
        print(arm,'pair',round(r['baseline']['hard_change']['pair'],4),'base',round(r['base_high'],4),
              'recovery',round(r['base_defaults_hard'],4),[round(s[k]['original'],4) for k in ('same','other','uniform','hard_top') if k in s],
              'follow',round(s['other']['donor_rule'],4) if s else '-',flush=True)
    save(out/'swap.json',info);seal(out,dict(stage=stage,split=split))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
