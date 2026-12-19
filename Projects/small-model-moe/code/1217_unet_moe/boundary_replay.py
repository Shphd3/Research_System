"""Use only realized losses in a separate calibration split; decisions use causal inputs."""
from universal import *
import torch,subprocess
import torch.nn.functional as F
from probe_capture import capture,agreement,load_model,data
from functional_probe import encode
from topk_sae import TopKSAE
from nested_probe import _pack,_cross_token,_design,_scores
from choice_probe import predict
from pair_response import choose_pair
from boundary_gate import calibrate_boundary,apply_boundary
from text_verify import masks

def load_dict(p):
    a=torch.load(p,map_location='cpu',weights_only=False)
    net=TopKSAE(**a['config']['shape'])
    net.load_state_dict(a['model'])
    return net.cuda().requires_grad_(False).eval()

@torch.no_grad()
def opponents(x,w):
    scores=F.linear(x,w)
    a=choose_pair(scores)
    rank=scores.argsort(dim=1,descending=True)
    i,j=rank[:,0],rank[:,2]
    lo,hi=torch.minimum(i,j),torch.maximum(i,j)
    b=lo*(7-lo)//2+hi-lo-1
    return scores.cpu().numpy(),a.cpu().numpy(),b.cpu().numpy()

def features(reference,train,test,t,u,table,seed):
    s=reference/f's{seed}'
    with np.load(s/'nested_fit.npz') as f:
        fit={k:f[k] for k in ('fine_id','common_id','parent','wrong','prototype','placebo','additive','fine','common','nested')}
    nf,ng=len(fit['fine_id']),len(fit['common_id'])
    nftr={}
    for key,label in [('F','fine_id'),('G','common_id')]:
        net=load_dict(s/key/'final.pt')
        nftr[key]=[_pack(encode(net,x[key]),fit[label],1024) for x in (train,test)]
    X,Z=(_design(nftr['F'][i],nftr['G'][i],nf,ng,fit['parent'],fit['wrong']) for i in range(2))
    tx=_cross_token(X,t.astype(np.int64),8192,ng+3*nf).astype(np.float64)
    den=np.bincount(t,minlength=8192)+32.
    for name in ['common','fine','additive','nested','cluster','cluster_wrong']:
        if name in ('cluster','cluster_wrong'):
            w=np.zeros_like(fit['additive'])
            w[:nf+ng]=fit['prototype' if name=='cluster' else 'placebo']
        else:w=fit[name]
        yield name,_scores(Z,u,tx,den,table,w)

def decide(d,ref,train_x,cal_x,ev_x,dev_word,ca,ev,w,seed):
    d.mkdir()
    t=dev_word
    u=np.r_[ca['token'],ev['token']]
    m=len(ca['token'])
    test={k:torch.cat([cal_x[k],ev_x[k]]) for k in ('X','G','F')}
    logits,a,b=opponents(test['X'],w)
    assert np.array_equal(a,np.r_[ca['native'],ev['native']])
    with np.load(ref/'calibration.npz') as f:base=predict(f,u,test['X'].cpu().numpy())
    table=np.load(ref/'calibration.npz')['table']
    choices={'native':a[m:]}
    pred={};coefs={};eligible=None
    def calibrate(name,token,other):
        nonlocal eligible
        kwargs=lambda ix:dict(token_pred=token[ix] if token is not None else None,extra=other[ix] if other is not None else None)
        fit=calibrate_boundary(logits[:m],a[:m],b[:m],ca['losses'],**kwargs(slice(None,m)))
        ch,y,take=apply_boundary(fit,logits[m:],a[m:],b[m:],**kwargs(slice(m,None)))
        assert np.array_equal(ch,np.where(take&(y<0),b[m:],a[m:]))
        if eligible is None:eligible=take
        else:assert np.array_equal(take,eligible)
        choices[name]=ch
        pred[name]=y.astype('f')
        for k,v in fit.items():coefs[name+'_'+k]=np.asarray(v)
    calibrate('margin',None,None)
    calibrate('token',base['token'],None)
    calibrate('linear',base['token'],base['linear'])
    for mode,z in features(ref,train_x,test,t,u,table,seed):
        calibrate(mode,base['token'],z)
    np.savez_compressed(d/'fits.npz',**coefs)
    np.savez_compressed(d/'predictions.npz',**pred)
    np.savez_compressed(d/'routes.npz',**{k:v.astype(np.uint8) for k,v in choices.items()},
                        eligible=eligible,second=b[m:].astype(np.uint8))
    print('selected',seed,int(eligible.sum()),flush=True)

def worker(spec,k,root):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0)
    source=spec['models'][k];d=root/source['label']
    d.mkdir()
    start=time.monotonic()
    m=load_model(source)
    ref=ROOT/'remote/n11a/results/train'/source['label']
    raw,groups=data(dict(dev=2048,eval=3072))
    rows=raw['eval'][1024:]
    first=raw['dev'][:1024];second=raw['dev'][1024:]
    train_x,_=capture(m,first,False)
    cal_x,ca=capture(m,second)
    ev_x,ev=capture(m,rows)
    with np.load(ROOT/source['root']/'tail_2048.npz') as f:stored=f['loss'][1024:3072]
    with np.load(ref/'observed.npz') as f:
        assert np.array_equal(f['dev_token'],first[:,:-1].ravel())
        assert not set(map(bytes,raw['eval'][:1024]))&set(map(bytes,rows))
    check=dict(calibration=agreement(ca),evaluation=agreement(ev,stored))
    save(d/'check.json',check)
    print('causal check',source['label'],check,flush=True)
    p=masks(rows,groups)
    np.savez_compressed(d/'observed.npz',**ev,**{k:v.ravel() for k,v in p.items()})
    np.savez_compressed(d/'calibration.npz',**ca)
    for seed in [61,62]:
        decide(d/f's{seed}',ref,train_x,cal_x,ev_x,first[:,:-1].ravel(),ca,ev,m.layers[-1].router.weight,seed)
    from engine import fingerprint
    assert fingerprint(m)==read(ref/'finish.json')['unchanged']
    save(d/'done.json',dict(seconds=time.monotonic()-start,positions=len(ev['token']),device=torch.cuda.get_device_name(),
                            eval=digest(rows),calibration=digest(second),fit=digest(first),
                            lm=fingerprint(m),peak_bytes=torch.cuda.max_memory_allocated()))

def main(tag):
    spec=read(tag+'.json')
    out=Path(os.environ['OUT'])
    if len(sys.argv)>2:return worker(spec,int(sys.argv[2]),out/'measure')
    src=ROOT/'remote/n11a/results'
    assert sha(src/'manifest.json')==spec['dictionary_source']
    check_files(src,read(src/'manifest.json')['files'])
    d=out/'measure';d.mkdir()
    assert len(spec['models'])==4 and int(os.environ['EXPERIMENT_GPUS'])==2
    for lo in (0,2):
        workers=[]
        for rank in range(2):
            with (d/f'worker{lo+rank}.log').open('x') as f:
                workers.append(subprocess.Popen([sys.executable,'-u','boundary_replay.py',tag,str(lo+rank)],
                              stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank))))
        codes=[x.wait() for x in workers]
        for i,x in enumerate(codes):
            if x:print((d/f'worker{lo+i}.log').read_text()[-1200:])
        assert not any(codes)
    save(out/'verified.json',{m['label']:read(d/m['label']/'done.json') for m in spec['models']})
if __name__=='__main__':main(sys.argv[1])

