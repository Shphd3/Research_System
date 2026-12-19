"""U37. Last-position interchange on existing U-Net checkpoints.

Use hidden state substitutions with explicit ground-truth old function identities
ONLY to diagnose sufficient conditions. This is not a learned routing procedure.
"""
from universal import *
from engine import build,torch,F
from score import write
from book_score import data,condition
from pathlib import Path
import math,sys,subprocess

SOURCE=dict(single='u7_02',two='u27p_00',mid='u27b_00',both='u27m_00')

def check_input(t,dst):
    subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset',t,'--output',str(dst/(t+'.json'))],cwd=REPO,check=True)

@torch.no_grad()
def observe(m,x,with_qkv=False):
    items=[]
    for part in x.split(256):
        z=m(part,trace=True,last=True)
        h={k:z[k][:,-1] for k in ['fine','coarse','merged','weights']}
        h['value']=m.dec_attn.o_proj(z['read'][:,-1])
        h['logits']=z['logits']
        if with_qkv:
            h.update(q=z['q'][:,-1:].contiguous(),k=z['k'],v=z['v'])
        items.append(h)
    return {k:torch.cat([r[k] for r in items]) for k in items[0]}

def predict(m,x,a,w=None):
    b=m.dec_moe_norm((x+a).unsqueeze(1))
    v=m.dec_moe_norm(a.unsqueeze(1))
    # Flat routing, so C is present exclusively inside M and Q.
    g=None if w is None else w.unsqueeze(1)
    d=m._run_cross_moe(b,torch.zeros_like(b),v,g)[0][:,0]
    return m.lm_head(m.final_norm((x+a)+d))

def remap(raw,plans,old):
    alt=np.empty(len(raw),dtype=np.int64)
    for k in np.unique(plans):
        ix=np.flatnonzero(plans==k)
        for colour in np.unique(raw):
            sel=ix[raw[ix]==colour]
            donors=ix[raw[ix]!=colour]
            alt[sel]=old.choice(donors,len(sel))
    assert (plans==plans[alt]).all() and (raw!=raw[alt]).all()
    return alt

@torch.no_grad()
def cases(tag,seed,dose,dest,device,extra=None):
    src='models/'+SOURCE[tag]+'_'+str(seed)
    path=ROOT/src
    cfg=read(path/dose/'config.json')
    if dose=='H':
        check_input(registry_id(src),dest)
        check_input(registry_id(cfg['data']),dest)
        check_files(path,read(path/'manifest.json')['files'])
    rec=read(path/'manifest.json')['parents'][dose]['checkpoint']
    point=path/dose/'final.pt'
    assert sha(point)==rec['sha']
    ckpt=torch.load(point,weights_only=False,map_location='cpu')
    assert ckpt['step']==3024 and ckpt['config']==cfg
    m=build(cfg['arch']);m.load_state_dict(ckpt['model']);m.to(device).eval()
    assert m.source=='cf' and m.route=='flat' and m.use=='read' and m.carrier=='lexical' and m.site=='after'
    b,s,p,n,start,switch,joint,asset=data(cfg['data'],dose,1,64,2,0)
    assert switch==3024 and cfg['asset_hash']==asset
    truth=read(ROOT/cfg['data']/'truth.json')
    plans=b['tail_plan'];raw=b['tail_raw'];to=b['tail_other']
    y=b['tail_y'];x=b['tail_x']
    assert np.array_equal(np.unique(plans),np.arange(9,13)) and x.shape==(8192,45)
    rng=np.random.default_rng(114197)
    j=remap(raw,plans,rng)
    convert=lambda a:torch.as_tensor(a,device=device,dtype=torch.long)
    z=observe(m,convert(x),extra is not None)
    torch.testing.assert_close(predict(m,z['merged'],z['value']),z['logits'],atol=2e-5,rtol=1e-5)
    results=[]
    for synonym in (0,1):
        ref=plans-8+synonym*4
        ids=x.copy()
        if 'pairs' in truth:
            ids[:,43:]=np.array(truth['pairs'])[ref]
        else:ids[:,43]=np.array(truth['words'])[ref]
        gold=55+np.asarray(truth['by_plan'])[ref,raw-55]
        assert np.array_equal(y!=gold,b['classe']==2)
        a=observe(m,convert(ids),extra is not None)
        h=z['merged'];r=z['value'];old=a['merged'];changed=a['value']
        p=lambda x,u=r,w=None:predict(m,x,u,w)
        assert not torch.equal(old,h)
        torch.testing.assert_close(p(old,changed),a['logits'],atol=3e-5,rtol=1e-5)
        variants={
          'new':z['logits'],'old':a['logits'],'old_read':p(h,changed),
          'old_merge':p(old),'old_coarse':p((z['fine']+a['coarse'])/math.sqrt(2)),
          'old_fine':p((a['fine']+z['coarse'])/math.sqrt(2)),
          'old_router':p(h,r,a['weights']),'old_write':p(old,r,z['weights']),
          'wrong_merge':p(old[convert(to)]),'wrong_router':p(h,r,a['weights'][convert(to)]),
          'other_merge':p(old[convert(j)]),'other_router':p(h,r,a['weights'][convert(j)]),
          'other_read':p(h,changed[convert(j)]),
          'wrong_other_merge':p(old[convert(to[j])])}
        if extra is not None:variants=extra(m,z,a,to,j)
        packed=dict(y=y,raw=raw,plan=plans,old=ref,gold=gold,other=to,donors=j)
        for label,score in variants.items():
            assert score.isfinite().all()
            pred=score.argmax(-1).cpu().numpy()
            loss=F.cross_entropy(score,convert(y),reduction='none').cpu().numpy()
            packed[label+'_pred']=pred;packed[label+'_loss']=loss
            for f in (0,1):
                for k,name in enumerate(('held','seen','flip')):
                    take=(b['classe']==k)&condition(b,'tail',f)
                    left=take&(np.arange(len(pred))<to)
                    hit=pred==y
                    right=pred==gold
                    results.append(dict(tag=tag,seed=seed,dose=dose,family=f,
                        level='H' if (dose=='H')==(f==0) else 'L',category=name,synonym=synonym,change=label,
                        pairs=int(left.sum()),old_rule=(right&right[to])[left].mean(),paired=(hit&hit[to])[left].mean(),
                        accuracy=hit[take].mean(),nll=loss[take].mean(),parent_source=rec['sha']))
        np.savez_compressed(dest/f'{tag}_{dose}_{synonym}.npz',**packed)
    return results

def main(tag='u37',device='cuda'):
    out=ROOT/'analysis'/tag;out.mkdir()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    all_rows=[]
    for source in SOURCE:
        rows=[]
        for dose in ['H','L']:rows+=cases(source,82400,dose,out,device)
        all_rows+=rows
        for typ in ['held','flip']:
            print(source,typ,' '.join('%s=%.2f'%(kind,100*np.mean([r['paired'] for r in rows if r['level']=='H' and r['category']==typ and r['change']==kind])) for kind in dict.fromkeys(r['change'] for r in rows)),flush=True)
    write(out/'swaps.csv',all_rows)
    for f in ['interchange.py','cross.py','engine.py','book_score.py']:
        shutil.copy(HERE/f,out/f)
    seal(out,dict(stage=tag,source=SOURCE,device=torch.cuda.get_device_name(),metric='paired per within-level question, no training',cases=len(all_rows)))

if __name__=='__main__':main(*sys.argv[1:])

