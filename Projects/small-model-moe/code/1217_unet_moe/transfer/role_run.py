"""Attach a checked role-dependent learning schedule to the frozen SS2 suite."""
import run as context
from run import st,original_build,torch,SITE,os,shutil,sha,save,argparse
from role_rates import adapt_step,rate_spec,split
base_config=st.config

def build(k):
    m,_=split(k)
    if m.startswith('latent'):
        from feature_transfer import FeatureTransfer
        model=FeatureTransfer(m)
    else:
        model=original_build(m)
    model.arm_name=k
    return model

def config(item,cell,k,bundle):
    c=base_config(item,cell,k,bundle)
    c['train']['rates']=rate_spec(k)
    return c

def freeze(root,tag,arms,cells,lr):
    d,c=context.freeze(root,tag,arms,cells,lr)
    files=['role_run.py','role_rates.py']
    if any(k.startswith('latent') for k in arms):files.append('feature_transfer.py')
    for f in files:
        shutil.copyfile(SITE/f,root/'src'/f)
        c['source'][f]=sha(root/'src'/f)
    c.update(role_rates={k:rate_spec(k) for k in arms})
    save(root/'config.json',c)
    return d,c

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    p.add_argument('--lr',type=float,default=.003)
    args=p.parse_args()
    st.step=adapt_step(st.step)
    st.config=config
    st.freeze=freeze
    st.build=build
    st.coefficient=lambda k:0. if split(k)[0]=='flat0' else .01
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        st.suite(args.name,args.data,args.arms,args.cells,args.lr)

