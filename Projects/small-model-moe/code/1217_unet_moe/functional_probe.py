"""Measure frozen MoE expert-pair responses and fit reconstruction dictionaries only."""
from universal import *
import tempfile,subprocess
import torch
from probe_capture import data,observed,load_model,capture,agreement
from pair_response import choose_pair,PAIRS
from topk_sae import TopKSAE
from sae_fit import fit,check
from choice_probe import calibrate,predict,calibrate_sparse,predict_sparse

@torch.no_grad()
def encode(a,v):
    return tuple(torch.cat(z).cpu().numpy() for z in zip(*(a.encode(b) for b in v.split(4096))))

@torch.no_grad()
def reroute(m,net,e):
    w=m.layers[-1].router.weight
    return torch.cat([choose_pair(torch.nn.functional.linear(net(b)[0],w)) for b in e.split(4096)]).cpu().numpy()

def dictionary(c,x,d,source,seed,key,smoke=False):
    params=dict(c['dictionary'])
    if smoke:params.update(epochs=1,batch=512)
    t=time.monotonic()
    a=fit(x,d,seed,**params,provenance=dict(source=source,hook=key,inputs='train prefix only, frozen LM'),smoke=smoke)
    print('fit',d.name,seed,'steps',read(d/'metrics.json')['tb']['steps'],'seconds',round(time.monotonic()-t,2),flush=True)
    return a

def basic(m,obs,states):
    vocab=m.vocab
    train=calibrate(obs['dev_token'],states['dev']['X'].cpu().numpy(),obs['dev_losses'],vocab)
    pred=predict(train,obs['eval_token'],states['eval']['X'].cpu().numpy())
    return train,pred

def run_seed(m,states,obs,body,baseline,c,model,seed,out):
    from nested_probe import run as nested
    out.mkdir()
    values=baseline.copy()
    stats={};codes={}
    w=c['dictionary']['width']
    for key in ('F','G','X'):
        d=out/key
        source=states['train'][key]
        a=dictionary(c,source,d,model,seed,key)
        eval_x=states['eval'][key]
        stats[key],counts,mass=check(a,eval_x)
        dev,ev=(encode(a,states[split][key]) for split in ('dev','eval'))
        np.savez_compressed(d/'usage.npz',count=counts.cpu().numpy(),mass=mass.cpu().numpy())
        if key!='X':
            codes[key]=(dev,ev)
            continue
        rec=reroute(m,a,eval_x)
        torch.manual_seed(seed)
        rand=TopKSAE(m.dim,w,c['dictionary']['k'],source.mean(0)).to(source.device).eval().requires_grad_(False)
        for label,ds,es in [('sae',dev,ev),('random',encode(rand,states['dev'][key]),encode(rand,eval_x))]:
            means,n=calibrate_sparse(body['residual'],*ds,w)
            values[label]=predict_sparse(baseline['token'],*es,means)
            np.savez_compressed(d/(label+'_fit.npz'),means=means,count=n)
    t=time.monotonic()
    extra=nested(out,obs['dev_token'],obs['dev_losses'],codes['F'][0],codes['G'][0],
                 obs['eval_token'],codes['F'][1],codes['G'][1],width=w,seed=seed,span=256)
    assert set(extra)=={'fine','common','additive','nested','shuffled','within_token','cluster','cluster_wrong'}
    values.update(extra)
    assert all(x.shape==(len(obs['eval_token']),6) and np.isfinite(x).all() for x in values.values())
    picks={k:v.argmin(axis=1) for k,v in values.items()}
    picks['native']=obs['eval_native'];picks['reconstructed']=rec
    # Only the diagnostic upper bound is allowed to read the EVAL targets here.
    loss=obs['eval_losses']
    picks['oracle']=loss.argmin(1)
    native=picks['native']
    rows=np.arange(len(loss))
    np.savez_compressed(out/'routes.npz',**{k:z.astype(np.uint8) for k,z in picks.items()})
    report={k:dict(agree_native=float((z==native).mean()),loss=float(loss[rows,z].mean(dtype=np.float64)),
                   agree_oracle=float((z==picks['oracle']).mean())) for k,z in picks.items()}
    save(out/'evaluation.json',dict(stats=stats,results=report,pairs=PAIRS,positions=len(loss),seed=seed))
    print('evaluated',model['label'],seed,'conditional sec',round(time.monotonic()-t,2),flush=True)

def run_one(stage,mdef,smoke,out):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0)
    start=time.monotonic()
    print('device',torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    d=out/mdef['label']
    d.mkdir()
    m=load_model(mdef)
    from engine import fingerprint
    digest0=fingerprint(m)
    metadata=dict(stage=stage['offline'],device=os.environ['CUDA_VISIBLE_DEVICES'],name=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),cuda=torch.version.cuda,lm_sha=digest0,model=mdef)
    save(d/'source.json',metadata)
    if smoke:
        # No EVAL targets used during the preflight.
        inputs,_=data(dict(train=16,dev=32))
        train,_=capture(m,inputs['train'],False)
        v,obs=capture(m,inputs['dev'])
        state=agreement(obs)
        with tempfile.TemporaryDirectory(prefix='sae-check-',dir='/tmp') as tmp:
            directory=Path(tmp)/'check'
            a=dictionary(stage,train['X'],directory,mdef,61,'X',True)
            met=read(directory/'metrics.json')
            assert met['max_restore_delta']<1.e-5 and met['tb']['steps']==6
            s,_,_=check(a,v['X'])
            assert np.isfinite(s['fvu'])
            state.update(replay=met,quality=s,native=float(obs['original'].mean()))
        save(d/'check.json',state)
    else:
        inputs,groups=data(stage['items'])
        states,obs=observed(m,inputs,groups,mdef,d)
        body,base=basic(m,obs,states)
        np.savez_compressed(d/'calibration.npz',**{k:v for k,v in body.items() if k!='residual'})
        for seed in stage['dict_seeds']:
            run_seed(m,states,obs,body,base,stage,mdef,seed,d/f's{seed}')
    assert digest0==fingerprint(m)
    save(d/'finish.json',dict(unchanged=digest0,seconds=time.monotonic()-start,
                             peak=torch.cuda.max_memory_allocated(),smoke=smoke))

def main(tag):
    c=read(tag+'.json')
    assert c['offline']=='route_sae' and 'um1217_remote_n10e_results' in c['extra_assets']
    out=Path(os.environ['OUT'])
    count=int(os.environ['EXPERIMENT_GPUS'])
    if len(sys.argv)>2:
        i=int(sys.argv[2])
        run_one(c,c['models'][i],sys.argv[3]=='engineering',out/sys.argv[3])
        return
    assert len(c['models'])%count==0
    for mode in ['engineering','train']:
        prefix=out/mode
        prefix.mkdir()
        for lo in range(0,len(c['models']),count):
            workers=[]
            for j in range(count):
                index=lo+j
                with (prefix/f'worker{index}.log').open('x') as stream:
                    workers.append(subprocess.Popen([sys.executable,'-u','functional_probe.py',tag,str(index),mode],
                        stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(j))))
            rc=[a.wait() for a in workers]
            for j,z in enumerate(rc):
                if z:print((prefix/f'worker{lo+j}.log').read_text()[-1600:])
            assert not any(rc),rc
        arms={m['label']:read(prefix/m['label']/'finish.json') for m in c['models']}
        save(out/(mode+'_checked.json'),arms)
        print('complete',mode,len(arms),flush=True)
if __name__=='__main__':main(sys.argv[1])

