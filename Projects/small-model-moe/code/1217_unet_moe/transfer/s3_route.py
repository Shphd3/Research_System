"""Train compact conditional heads in sibling worlds without any cross-world state."""
from pathlib import Path
from functools import partial
import os,sys,shutil,argparse
import torch
import torch.nn.functional as F
SITE=Path(__file__).resolve().parent
DATA=SITE.parent/'synthetic_structure'
if not DATA.is_dir():DATA=SITE  # archived release
sys.path.insert(0,str(DATA))
import ss3_train as s
import ss_likelihood
import ss_model
from compact_run import setup,cr,st,Compact,compact_config,counted_train
from sources import ROOT,LOG,BASE,strict,verify,save,sha
assert s.st is st and cr._base_spec is s.config and cr.summarize is s.summarize
assert Path(ss_likelihood.__file__).resolve().parent==DATA
RAW_CHECK=st.check_log
RAW_EVAL=s.evaluate

@torch.no_grad()
def evaluate(m,content,truth):
    # "coarse" means predicted parent in SS3. "base" is the complete chain before
    # the conditional hidden correction. Only the former is compared against P.
    pairs=[]
    def parent(module,inputs,value):
        if value.ndim==3 and value.shape[0]==4 and value.shape[1]>16 and not pairs:
            pairs.append(value)
    paths=[]
    def full(module,inputs,output):
        y=dict(base=output['coarse'])
        if 'hard_coarse' in output:
            y['hard_base']=output['hard_coarse']
            p=output['soft_routes'][:,:4]
            g=pairs.pop().softmax(-1).transpose(0,1)
            y['coarse']=(g*p[:,:,None]).sum(1).clamp_min(1e-10).log()
            y['hard_coarse']=g[torch.arange(len(p),device=p.device),p.argmax(1)].clamp_min(1e-10).log()
        paths.append(y)
        # Exclude bare-correction logits from the baseline's P readout.
        return {k:v for k,v in output.items() if k not in ('coarse','hard_coarse')}
    handles=[m.pred.register_forward_hook(parent),m.register_forward_hook(full)]
    try:
        out=RAW_EVAL(m,content,truth)
    finally:
        for h in handles:h.remove()
    for key in paths[0]:
        q=torch.cat([v[key] for v in paths])
        label=torch.as_tensor(content.coarse_truth if 'coarse' in key else truth,device=q.device,dtype=torch.long)
        ce=F.cross_entropy(q,label,reduction='none')
        assert len(q)==len(truth) and torch.isfinite(ce).all()
        out[key+'_pred']=q.argmax(1).cpu().numpy().astype('u1')
        out[key+'_nll']=ce.cpu().numpy()
    return out

def freeze(root,tag,arms,cells,lr):
    assert lr==.003
    data,c=s.freeze(root,tag,arms,cells,lr)
    strict(['um1217_ss_tf9'],root/'reference_access.json')
    old=verify('ss_tf9')
    for fn in ['gates.py','ss_model.py','ss_inputs.py','ss_tasks.py']+FILES[:-1]:
        assert old['files']['src/'+fn]==c['source'][fn],fn
    shutil.copyfile(LOG.with_name('log.md'),root/'study.md')
    c.update(reference=sha(ROOT/'ss_tf9/manifest.json'),study=sha(root/'study.md'))
    save(root/'config.json',c)
    return data,c

FILES=['run.py','heads.py','function_bank.py','factor.py','product_features.py','correction_run.py',
       'metric_run.py','metric_write.py','stream_metric.py','compact.py','compact_run.py','s3_route.py']

def init():
    setup()
    s.EXTRA_FILES=[SITE/f for f in FILES]
    st.freeze=freeze
    st.check_log=partial(RAW_CHECK,mu=0.)
    cr.evaluate=evaluate

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    args=p.parse_args()
    init()
    torch.set_float32_matmul_precision('highest')
    s.suite(args.name,args.data,args.arms,args.cells,lr=.003)

