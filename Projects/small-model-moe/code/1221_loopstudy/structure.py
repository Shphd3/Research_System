"""Dispatch half of the effective L8 historical query-by-head MACs."""
from engine import *
from natural import mkpanel,ce
from innovation import parts,transform
from itertools import combinations
from stats import write
from policy import family
arms=['base-6000','full-6000']
def menus():
    z={}
    for name,ls in [('H',4),('F',6),('V',6)]:
        for sub in combinations(range(8),ls):
            suffix=''.join(map(str,sub))
            z[name+suffix]=name
    for k in ('0','1','4','16','stride'):z['W'+k]='W'
    return z
def group(k):
    t={int(c) for c in k[1:]}
    return all((i^1) in t for i in t)
def visible(p,name):
    # Relative age 0 is current position.
    T=p.k.shape[2]
    age=p.idx[:,:,None]-torch.arange(T,device='cuda')
    n=(p.idx+1).clamp_max(256)[:,:,None]
    cost=n//2+((n%4)==1).long()
    if name=='Wstride':
        keep=(age%2==0)&(age<2*cost)
    else:
        m=int(name[1:])
        keep=(age>=n-m)|(age<cost-m)
    mask=p.m8&keep[:,None]
    assert mask.sum()*2==p.m8.sum()
    return mask
def pieces(p):
    n=p.n
    j=n.body_layer_map[7]
    g=n.q_gates[7](p.xn).sigmoid().transpose(1,2).unsqueeze(-1)
    old,new=[r.chunk(2,-1) for r in (p.r7,p.r8)]
    s=n.og_body[j](p.xn).unflatten(-1,(8,128)).transpose(1,2)
    inc0=g*(n.yn_raw(new[0])-n.yn_raw(old[0]))*n.raw_scale[7].reshape(1,8,1,128)
    inc1=(1-g)*(n.yn_src(new[1])-n.yn_src(old[1]))*s
    wo=n.body_wo[j].weight.unflatten(1,(8,128))
    return torch.einsum('bhqcd,ehd->chbqe',torch.stack([inc0,inc1],-2),wo)
def delta(p,name,pi,basic):
    if name[0]=='W':
        return p.project(8,p.xn,native_sdpa(p.q[8],p.k,p.v,visible(p,name)))-p.ao
    if name=='drop0':
        v,f=p.r8.chunk(2,-1)
        return p.project(8,p.xn,torch.cat([torch.zeros_like(v),f],-1))-p.ao
    if name in basic:return basic[name]
    heads=[int(k) for k in name[1:]]
    branch=pi[1] if name[0]=='F' else pi[0] if name[0]=='V' else pi.sum(0)
    return branch[heads].sum(0)
def step(net,f,x,names,verify):
    p,y=mkpanel(net,f,x,verify)
    a=p.logits(p.h9).log_softmax(-1);prob=a.exp()
    ref=ce(a,y)
    out={'A':ref}
    bs=parts(p);pi=pieces(p)
    if verify:
        err=(p.ar-p.ao-pi.sum((0,1))).abs().mean().item()
        print('heads',err,flush=True);assert err<1e-4
        for key in ('H0245','F123456','V013457'):
            h=torch.arange(8,device='cuda')
            mm=sum((h==int(k)).int() for k in key[1:]).bool()
            mask=torch.stack([mm if key[0]!='F' else mm&False,mm if key[0]!='V' else mm&False],1)
            mixed=torch.where(mask[None,:,None,:,None],p.r8.unflatten(-1,(2,128)),p.r7.unflatten(-1,(2,128))).flatten(-2)
            assert (delta(p,key,pi,bs)-(p.project(8,p.xn,mixed)-p.ao)).abs().mean()<1e-4
    for start in range(0,len(names),6):
        inc={k:delta(p,k,pi,bs) for k in names[start:start+6]}
        h=transform(p,inc)
        for k,v in h.items():
            log=p.logits(v).log_softmax(-1)
            out[k]=ce(log,y)-ref
            out['kl_'+k]=((a-log)*prob).sum(-1)
    return npdict(out)
def shortlist(o,case):
    d=dict(np.load(o/f'str_fit_{case}.npz'))
    m=menus()
    chosen={}
    for cat in ['H','F','V','W','G']:
        eligible=[k for k,c in m.items() if c==cat or (cat=='G' and c=='H' and group(k))]
        chosen[cat]=sorted(set(min(eligible,key=lambda k:d[pre+k].mean()) for pre in ('','kl_')))
    return chosen
def select(o,l):
    selected={};rows=[]
    for case in arms:
        names=shortlist(o,case)
        dev=np.load(o/f'str_dev_{case}.npz')
        fit=np.load(o/f'str_fit_{case}.npz')
        selected[case]={}
        for cat,ls in names.items():
            chosen=min(ls,key=lambda k:dev[k].mean())
            selected[case][cat]=chosen
            for name in ls:rows.append(dict(case=case,cat=cat,action=name,fit=fit[name].mean(),KL=fit['kl_'+name].mean(),dev=dev[name].mean(),chosen=name==chosen))
        selected[case]['best']=min(selected[case].values(),key=lambda k:dev[k].mean())
    (l/'structure.json').write_text(json.dumps(selected,indent=2))
    write(l/'structure_dev.csv',rows)
    print(selected,flush=True)
def info(o,l,case,split):
    if split=='fit':return list(menus())
    if split=='dev':return sorted(set(k for ls in shortlist(o,case).values() for k in ls))
    z=json.load(open(l/'structure.json'))[family(case)]
    return sorted(set(list(z.values())+['parallel','perp','V0','source','W0','drop0','B']))
@torch.inference_mode()
def main():
    o,l=map(Path,sys.argv[1:3])
    setup()
    for case in sys.argv[4:]:
        splits=sys.argv[3].split(',')
        if all((o/f'str_{s}_{case}.npz').exists() for s in splits):continue
        clock=time.time();net,f=start(case)
        for split in splits:
            dest=o/f'str_{split}_{case}.npz'
            if dest.exists():continue
            names=info(o,l,case,split)
            print('begin',case,split,len(names),flush=True)
            xs=[];refs=[]
            for dom in ['web','news']:
                x=np.load(o/f'data_{split}_{dom}.npz')['ids']
                size=256 if split=='fit' else len(x)
                xs.append(x[:size])
                file=o/f'raw_{split}_{dom}_{case}.npz'
                if file.exists():refs.append(np.load(file)['A'][:size])
            x=gpu(np.concatenate(xs))
            chunks=[]
            for i,b in enumerate(x.split(16 if split=='long' else 48)):
                chunks.append(step(net,f,b,names,i==0))
                if (i+1)%12==0:print('batch',i+1,round(time.time()-clock,2),flush=True)
            if refs:
                err=np.abs(np.concatenate([v['A'] for v in chunks])-np.concatenate(refs)).mean()
                print('raw MAE',float(err),flush=True);assert err<1e-4
            out=merge(dest,chunks)
            print('saved',case,split,out['A'].shape,round(time.time()-clock,1),flush=True)
        del net,f
    if sys.argv[3]=='fit,dev':select(o,l)
if __name__=='__main__':main()
