"""Reuse the D16 intervention on the combined model. Only edit proportions are exchanged."""
from util import *
import torch,sys
import torch.nn.functional as F
from confirm import restore
from measure import evaluate,datasets
from intervene import choose_donors

@torch.no_grad()
def states(m,docs,target):
    result={}
    for batch,pos in zip(docs.split(256),target.split(256)):
        i=torch.arange(len(batch),device=docs.device)
        x=batch[:,:-1]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=m.encode(x)
            logits=m.lm_head(h).float()
            lp=logits.log_softmax(-1)
            g,beta=m.editor.route(x,m.coverage,h,lp)
            if m.parts:
                mix,addr=m.address(h,x,lp)
                addr=addr[i,:,pos]
                frac=mix[i,pos]
                memory=torch.zeros_like(lp[:,0]).scatter_add(-1,x,(frac[:,1:,None]*addr).sum(1))
                amount=frac[:,:1]
            else:
                memory=torch.zeros_like(lp[:,0]);amount=torch.ones_like(memory[:,:1])
        for k,v in dict(raw=logits[i,pos],lp=lp[i,pos],g=g[i,pos],beta=beta[i,pos],memory=memory,amount=amount).items():
            result.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in result.items()}

def replay(m,z,g):
    if g is None:return z['amount']*z['lp'].exp()+z['memory']
    logits=m.editor.revise(z['raw'],z['lp'],g,z['beta'])
    return z['amount']*logits.softmax(-1)+z['memory']

@torch.no_grad()
def audit(p,split,out):
    m=restore(p)
    cfg=json.load(open(p/'config.json'))
    folder=ROOT/cfg['data']
    pack=datasets(cfg['data'],split,'cuda')
    docs,_,meta=pack
    baseline=evaluate(m,pack,128,output=out/(p.name+'_pred.npz'))
    m.eval()
    changed=meta[:,0]==4
    high=meta[:,0]==0
    y=docs[torch.arange(len(meta),device='cuda'),meta[:,1]]
    report=dict(baseline=baseline)
    edit=getattr(m,'editors',0)
    pred=np.load(out/(p.name+'_pred.npz'))
    if not edit:
        guess=torch.tensor(pred['pred'],device='cuda')
    else:
        states_all=states(m,docs,meta[:,1]-1)
        guess=replay(m,states_all,None).argmax(1)
    report.update(base_high=float((guess[high]==meta[high,5]).float().mean()),
              base_defaults_hard=float((guess[changed]==meta[changed,5]).float().mean()),
              base_accuracy_hard=float((guess[changed]==y[changed]).float().mean()))
    if not edit:return report
    tr=np.load(folder/'train.npy')
    mt=np.load(folder/'train_meta.npy')
    t=json.load(open(folder/'truth.json'))
    q=meta[changed].cpu().numpy()
    def_id=np.array(t['item_default_color'])[q[:,3]]
    info={k:v[changed] for k,v in states_all.items()}
    original=y[changed]
    g=info['g']
    gate_total=g[:,1:].sum(1,keepdim=True)
    data=dict(meta=q,answer=original.cpu().numpy(),gate=g.cpu().numpy(),base=guess[changed].cpu().numpy(),
              high_gate=states_all['g'][high].cpu().numpy(),amplitude=info['beta'].cpu().numpy(),
              pointer=1-info['amount'].cpu().numpy())
    cases={'self':g,'off':None,'rotate':torch.cat((g[:,:1],g[:,1:].roll(1,1)),1),
           'uniform':torch.cat((g[:,:1],(gate_total/edit).expand_as(g[:,1:])),1),
           'hard_top':F.one_hot(g.argmax(1),1+edit).float()}
    targets={}
    for r,kind in enumerate(('same','other')):
        idx=choose_donors(q,mt,kind,17017+r)
        donors=states(m,torch.tensor(tr[idx].astype('int64'),device='cuda'),
                              torch.tensor(mt[idx,1]-1,device='cuda'))
        u=donors['g']
        cases[kind]=u
        cases[kind+'_shape_only']=torch.cat((g[:,:1],gate_total*u[:,1:]/u[:,1:].sum(1,keepdim=True).clamp_min(1.e-35)),1)
        data['donor_'+kind]=idx
        expected=np.array(t['color_vocab_ids'])[np.array(t['group_color_map'])[mt[idx,4],def_id]]
        targets[kind]=torch.tensor(expected,device='cuda')
    assert torch.equal(targets['same'],original) and torch.all(targets['other']!=original)
    data['other_target']=targets['other'].cpu().numpy()
    report.update(answers={},public_gate=states_all['g'][high].mean(0).tolist(),
                  gate_by_rule=[g[meta[changed,4]==i].mean(0).tolist() for i in range(1,5)],
                  mean_amplitude=float(info['beta'].mean()),mean_pointer=float((1.-info['amount']).mean()))
    for kind,v in cases.items():
        probability=replay(m,info,v)
        ans=probability.argmax(-1)
        target=targets['other'] if kind.startswith('other') else original
        report['answers'][kind]=dict(original=float((ans==original).float().mean()),
            donor_rule=float((ans==target).float().mean()),
            nll=float(-probability.gather(-1,original[:,None]).clamp_min(1.e-35).log().mean()))
        data[kind]=ans.cpu().numpy()
    actual=pred['pred'][changed.cpu().numpy()]
    report['different_answers']=int(np.sum(data['self']!=actual))
    assert report['different_answers']<=1
    np.savez(out/(p.name+'_graft.npz'),**data)
    return report

def run(group,split):
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    out=ROOT/(group+'_'+split+'_swap');out.mkdir()
    results={}
    for file in ['hybrid_audit.py','hybrid.py','intervene.py','measure.py','confirm.py','util.py']:
        shutil.copy(HERE/file,out/file)
    for p in sorted((ROOT/group).glob('s*/final.pt')):
        name=p.parent.name.split('_',1)[1]
        x=audit(p.parent,split,out)
        results[name]=x
        print(group,name,x['baseline']['hard_change']['pair'],x['base_defaults_hard'],
              x.get('answers',{}).get('other',{}).get('donor_rule'),flush=True)
    save(out/'swap.json',results)
    seal(out,dict(stage=group,split=split,transplant='edit simplex only, beta and pointer held at receiver',
                  shapes='donor profile scaled to original sum of edit weights'))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])

