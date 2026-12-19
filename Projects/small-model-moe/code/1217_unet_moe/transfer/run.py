"""Reuse an archived training suite unchanged and attach a separately audited prediction head."""
import os,sys,shutil,argparse
from pathlib import Path
SITE=Path(__file__).resolve().parent
HOME=Path('/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure')
REF=os.environ.get('TF_PARENT','ss_p1')
sys.path.insert(0,str(HOME/REF/'src'))
import ss_train as st
from sources import ROOT,BASE,LOG,read,save,verify,strict,sha
from heads import ARMS,Separated
import torch

original_freeze=st.freeze
original_build=st.build
def freeze(root,tag,arms,cells,lr):
    assert ROOT==HOME
    strict(['um1217_'+REF],root/'baseline_access.json')
    verify(REF)
    ref=read(HOME/REF/'config.json')
    data,spec=original_freeze(root,tag,arms,cells,lr)
    assert all(v==spec['source'][k] for k,v in ref['source'].items())
    for k in ['reader','torch','gpu','mem']:
        assert spec[k]==ref[k],k
    # Each SS2 corpus has its own identifiability certificate, verified by the original suite.
    def libraries(x):
        return {p:h for p,h in x['extras'].items() if '/certificates/' not in p}
    assert libraries(spec)==libraries(ref)
    for f in sources():
        shutil.copyfile(SITE/f,root/'src'/f)
        spec['source'][f]=sha(root/'src'/f)
    shutil.copyfile(LOG.with_name('log.md'),root/'study.md')
    spec.update(baseline=REF,baseline_hash=sha(HOME/REF/'manifest.json'),study=sha(root/'study.md'))
    save(root/'config.json',spec)
    return data,spec

def sources():
    return ['heads.py','function_bank.py','run.py']

def build(k):
    return Separated(k) if k in ARMS else original_build(k)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('data')
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--arms',nargs='+',default=ARMS)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    args=p.parse_args()
    st.freeze=freeze
    st.build=build
    st.MODES=(*st.MODES,*ARMS)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        st.suite(args.name,args.data,args.arms,args.cells,args.lr)

