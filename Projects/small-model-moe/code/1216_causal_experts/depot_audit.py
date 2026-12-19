"""Frozen mechanism checks; label and site information are consulted after inference."""
import torch,sys
from util import *
from transfer import create
from measure import evaluate,datasets
from itertools import permutations

@torch.no_grad()
def audit(path,split='dev',device='cuda',out=None):
    s=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    c=s['config'];m=create(**c['arch'])
    m.load_state_dict(s['model']);m.trusted_inputs=True;m.to(device).eval()
    pack=datasets(c['data'],split,device)
    x=pack[0][:,:-1];meta=pack[2]
    gates=[]
    if m.parts:
        for row,lab in zip(x.split(256),meta.split(256)):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=m.encode(row)
                g=m.route(row,h,())
                gates.append(g[torch.arange(len(row),device=device),lab[:,1]-1].cpu())
        gs=torch.cat(gates).numpy()
    else:gs=np.ones((len(x),1))
    results={}
    for name,toggle in [('all',[]),('common',['memory']),('wrong_branch',['rotate']),('uniform',['uniform']),('no_history',['context'])]:
        if not m.parts and toggle:continue
        z=evaluate(m,pack,256,disable=toggle,output=(out/(path.name+'_'+name+'.npz') if out else None))
        results[name]=z
    info=meta.cpu().numpy()
    sel=info[:,0]==4;gate=gs[sel]
    results['gate']=dict(mean=gate.mean(0).tolist(),top=np.bincount(gate.argmax(1),minlength=gs.shape[1]).tolist(),
                         peak=float(gate.max(1).mean()),by_group=[gs[(info[:,4]==j)&(info[:,0]>0)].mean(0).tolist() for j in range(5)])
    if out:np.save(out/(path.name+'_gate.npy'),gs)
    return results

def main():
    stage=sys.argv[1];base=ROOT/stage
    out=ROOT/(stage+'_dev_audit');out.mkdir()
    shutil.copy(__file__,out/Path(__file__).name)
    all_results={}
    for name in sys.argv[2:]:
        p=next(base.glob('s*_'+name))
        r=audit(p)
        print(name, [round(v['hard_change']['pair'],4) for k,v in r.items() if k!='gate'],r['gate']['top'],flush=True)
        all_results[name]=r
    save(out/'metrics.json',all_results)
    seal(out,dict(stage=stage,split='dev'))
if __name__=='__main__':main()
