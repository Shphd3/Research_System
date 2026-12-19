"""Post-hoc H59-60. Pick a single read time per model using fresh REGULAR tables.
New low-frequency examples never enter the timing decision. No training.
"""
from common import *
from measure import verified,OUT,store,immutable
from timing_data import DIR
from crossed import addr,verify,AXES,POS
from e11_rounds import permute_codes
import e13,e15
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import multiprocessing
def swap(m,h,j,key,value):
    layer=m.layers()[j]
    u=layer.ln_a(key);v=layer.ln_a(value)
    q,k=layer.w_q(u)[:,None],layer.w_k(u)[:,None]
    v=layer.w_v(v)[:,None]
    a=F.scaled_dot_product_attention(q,k,v,attn_mask=m.mask_at(j))[:,0]
    y=h[j]+layer.w_o(a)
    y=(y+layer.w_2(F.gelu(layer.w_1(layer.ln_m(y)))))[:,-1:]
    for t in range(j+1,4):
        y=m.layers()[t](torch.cat((h[t][:,:-1],y),1),m.mask_at(t))[:,-1:]
    return m.head(m.ln_o(y[:,0]))
def paste(old,changed,complete=False):
    s=old.clone()
    if complete:s[:,:-1]=changed[:,:-1]
    else:s[:,POS]=changed[:,POS]
    assert torch.equal(s[:,-1],old[:,-1])
    return s
def direct(m,h,j,changed):
    a=paste(h[j],changed,True)
    s=m.layers()[j](a,m.mask_at(j))[:,-1:]
    for t in range(j+1,4):s=m.layers()[t](torch.cat((h[t][:,:-1],s),1),m.mask_at(t))[:,-1:]
    return m.head(m.ln_o(s[:,0]))
def evaluate(m,d,regular,quick):
    n=64 if quick else len(d['y'])
    values={};checks=[]
    def put(name,v):
        assert torch.isfinite(v).all()
        values.setdefault(name,[]).append(v.argmax(1).cpu().numpy().astype('i2'))
    for i in range(0,n,128):
        x,g,tgt=[torch.as_tensor(d[k][i:i+min(128,n)],dtype=torch.long) for k in ('x','y','target')]
        ix=torch.arange(len(g));log,h=m(x,True)
        assert torch.equal(x[ix,torch.tensor(POS)[tgt]],g)
        put('native',log)
        donors={}
        for kind in (['code'] if regular else ['addr','code']):
            for axis,bit in AXES.items():
                label=kind+'_'+axis
                y=addr(x,axis) if kind=='addr' else permute_codes(x,bit)
                assert torch.equal(verify(x,y,ix,tgt),g[ix^bit])
                z,ctx=m(y,True);put('natural_'+label,z);donors[label]=ctx
        for j in [1,2]:
            tag='r'+str(j+1)+'_';s=h[j]
            base=swap(m,h,j,s,s)
            err=float((base-log).abs().max())
            checks.append(err)
            assert err<1e-4 and torch.equal(base.argmax(1),log.argmax(1)),(i,j,err)
            holder={}
            for key,states in donors.items():
                v=paste(s,states[j],regular);holder[key]=v
                if regular:
                    resp=swap(m,h,j,v,v)
                    if quick or not i:
                        check=direct(m,h,j,states[j])
                        err=float((check-resp).abs().max())
                        checks.append(err)
                        assert err<1e-4 and torch.equal(check.argmax(1),resp.argmax(1))
                    put(tag+key,resp)
                else:
                    put(tag+'K_'+key,swap(m,h,j,v,s))
                    put(tag+'V_'+key,swap(m,h,j,s,v))
            if not regular:
                for u in AXES:
                    for v in AXES:
                        put(tag+'double_'+u+'_'+v,swap(m,h,j,holder['addr_'+u],holder['code_'+v]))
    scores={k:np.concatenate(v) for k,v in values.items()}
    assert {v.shape for v in scores.values()}=={(n,)}
    scores['gold']=d['y'][:n]
    return scores,max(checks)
def rates(scores):
    y=scores['gold'];idx=np.arange(len(y))
    def chosen(t,k,u):return float((scores['r'+str(t)+'_'+k]==y[idx^u]).mean())
    return [np.mean([chosen(j,'code_'+a,b) for a,b in AXES.items()]) for j in [2,3]]
@torch.no_grad()
def one(job):
    exp,arm,seed,root,place,cksha,quick=job
    torch.set_num_threads(1)
    start=time.monotonic()
    owner=e15 if exp=='e15' else e13
    material=owner.raw(seed,'confirm');_,_,digest=owner.inputs(material,arm,seed)
    source=root/str(seed)/arm
    path=source/('s8.pt' if quick else 's8192.pt')
    assert not cksha or sha(path)==cksha
    obj=torch.load(path,map_location='cpu',weights_only=False)
    m=owner.factory(seed,arm).eval()
    m.load_state_dict(obj['model'])
    assert m.digest()==jload(source/'done.json')['final'] and obj['input_sha']==digest
    file=DIR/f'{seed}.npz';assert sha(file)==jload(DIR/'manifest.json')[file.name]
    sub=place/(arm+'_'+str(seed));sub.mkdir()
    with np.load(file) as raw:
        def panel(tag):return {k.split('_',1)[1]:raw[k] for k in raw.files if k.startswith(tag+'_')}
        out,check=evaluate(m,panel('regular'),True,quick)
        a,b=rates(out);pick=2 if a>=b else 3
        np.savez_compressed(sub/'calibration.npz',**out)
        write(sub/'selection.json',dict(seed=seed,arm=arm,second=float(a),third=float(b),pick=pick,
                    before_rare=True,digest=m.digest(),table=sha(file),ckpt=sha(path)))
        test,other=evaluate(m,panel('rare'),False,quick)
    np.savez_compressed(sub/'low.npz',**test)
    write(sub/'checked.json',dict(regular_n=len(out['gold']),rare_n=len(test['gold']),maximum_error=max(check,other),
                              elapsed=time.monotonic()-start,selected=pick,device='cpu',torch=torch.__version__))
    print('verified',seed,arm,pick,round(time.monotonic()-start,1),'err',max(check,other),flush=True)
    return seed
def main(at):
    torch.set_num_threads(1)
    jobs=[];quick=at.startswith('smoke')
    if quick:
        dest=ROOT/'local-engineering'/('timing-'+at);dest.mkdir()
        jobs=[('e15','Rec',82400,ROOT/'local-engineering/sm15a/smoke',dest,None,True)]
        one(jobs[0]);return
    for exp,batch,names in [('e15',82400,['Rec','ZeroRec']),('e13',82200,['Rec'])]:
        source=ROOT/exp/'confirm'/'r01'
        cert=verified(source);raw=source/'confirm'
        dig={i['path']:i['sha256'] for i in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
        dest=OUT/f'{exp}_timing_confirm_{at}';dest.mkdir()
        for arm in names:
            for s in range(batch+1,batch+13):
                k=str(raw/str(s)/arm/'s8192.pt')
                jobs.append((exp,arm,s,raw,dest,dig[k],False))
    assert len(jobs)==36
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as p:
        assert len(list(p.map(one,jobs)))==36
if __name__=='__main__':main(sys.argv[1])
