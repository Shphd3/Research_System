"""F8 reuses F7's complete training and restoration, changing only the key and dB."""
from correction_run import *
import correction_run as cr
from metric_write import Metric,parse,CONDITIONS

def metric_config(item,cell,k,bundle):
    c=cr.config(item,cell,k,bundle)
    m,s,g=parse(k)
    c['train']['conditional_sgd'].update(keep=1024,full=1024,hidden=16,sides=CONDITIONS[s],ema=.125,
        damping={'d5':.005,'d05':.0005}.get(s,.001),iterations=14,
        derivative='update direction may use factored empirical inverse metric. Prediction reads unchanged key.')
    return c

def metric_freeze(root,tag,arms,cells,lr):
    d,c=cr.freeze(root,tag,arms,cells,lr)
    for f in ['stream_metric.py','metric_run.py','metric_write.py']:
        shutil.copyfile(SITE/f,root/'src'/f)
        c['source'][f]=sha(root/'src'/f)
    save(root/'config.json',c)
    return d,c

def counted_train(dest,*args,**kwargs):
    out=cr.train(dest,*args,**kwargs)
    a=torch.load(dest/'final.pt',map_location='cpu',weights_only=False)
    assert a['model']['examples'].item()==a['step']*BATCH
    for w in ('evidence','context'):
        if w in a['config']['train']['conditional_sgd']['sides']:
            assert abs(a['model'][w].trace().item()-(1-.875**a['step']))<.0001
        else:
            assert a['model'][w].abs().max()==0
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    args=p.parse_args()
    cr.parse=parse
    st.freeze=metric_freeze;st.config=metric_config;st.coefficient=cr.coefficient
    st.step=cr.step;st.train=counted_train;st.build=Metric
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        st.suite(args.name,args.data,args.arms,args.cells,.003)

