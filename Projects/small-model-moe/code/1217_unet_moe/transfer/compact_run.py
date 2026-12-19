"""Compact update path, comparing width under the same sampler and fixed model size."""
from metric_run import cr,st,torch,os,argparse,metric_freeze,counted_train,save,sha,shutil,SITE
from compact import Compact,CONDITIONS,parse,plan,update_

def compact_config(item,cell,k,bundle):
    c=cr.config(item,cell,k,bundle)
    m,s,g=parse(k)
    w,v,h=plan(s)
    c['train']['conditional_sgd'].update(keep=32*v,full=32*v,hidden=h,sides=CONDITIONS[s[1:]],ema=.125,
        expert_width=w,damping={'d5':.005,'d05':.0005}.get(s[1:],.001),iterations=14,
        derivative='update direction may use factored empirical inverse metric. Prediction reads unchanged key.')
    return c

def extras(root,c):
    for f in ['compact.py','compact_run.py']:
        shutil.copyfile(SITE/f,root/'src'/f)
        c['source'][f]=sha(root/'src'/f)
    save(root/'config.json',c)

def compact_freeze(root,tag,arms,cells,lr):
    d,c=metric_freeze(root,tag,arms,cells,lr)
    extras(root,c)
    return d,c

def setup():
    cr.parse=parse
    cr.normalized_step_=update_
    st.freeze=compact_freeze;st.config=compact_config;st.coefficient=cr.coefficient
    st.step=cr.step;st.train=counted_train;st.build=Compact

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    args=p.parse_args()
    setup()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        st.suite(args.name,args.data,args.arms,args.cells,.003)

