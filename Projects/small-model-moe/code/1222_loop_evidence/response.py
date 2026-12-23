"""Contrast endpoint interventions on L9. No search over routing rules."""
from bridge import *
from tasks import load
from itertools import product
from qualify import select
NAMES='HSIG'
powers=[''.join(k for k,j in zip(NAMES,v) if j) or 'z' for v in product([0,1],repeat=4)]
def branches(p):
    return dict(A=p.h8,B=p.fo+p.ffn(8,p.fo,p.s),D=p.fo,E=p.z)
def cal_norm(n,f,case):
    path=out/f'{case}_temp.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cuda')
    arr=[];labels=[]
    for k,x in enumerate(gpu(getdata('cal')).split(32)):
        p,y=panel(n,f,x,k==0);states=branches(p)
        arr.append({s:n.nf(z).flatten(0,1) for s,z in p.finish_many(states).items()})
        labels.append(y.flatten())
    y=torch.cat(labels)
    cal={}
    for s in arr[0]:
        X=torch.cat([q[s] for q in arr])
        W=n.head.weight
        assert n.head.bias is None
        cal['avg'+s]=n.head(X.mean(0)).view(1,1,-1)
        true=(X*W[y]).sum(-1).double().sum()
        c=1.
        for it in range(8):
            grad=-true;hess=0.
            for piece in X.split(1024):
                logits=n.head(piece);mult=(c*logits).softmax(-1)
                av=(mult*logits).sum(-1)
                grad=grad+av.double().sum()
                hess=hess+((mult*logits**2).sum(-1)-av**2).double().sum()
            c=max(.1,min(5.,c-float(grad/hess)))
            if abs(float(grad/len(X)))<1.e-6:break
        print(case,s,'temperature inverse',round(c,6),'grad',round(float(grad/len(X)),8),flush=True)
        assert abs(float(grad/len(X)))<.0002
        cal[s]=c
    torch.save(cal,path)
    return cal
def final9(p,current,history):
    src=p.s+[unit_rms(history)]
    xn=p.an(9,current,src);r=native_sdpa(p.project_q(9,xn),p.k,p.v,p.m9)
    y=current+p.project(9,xn,r)
    inp=p.xf(9,y,src)
    tot=p.n.ffn(inp,9,2)
    shared=p.shared(9,y,src)
    moe=p.n.ffn
    hg=moe.gates[9](inp.flatten(0,1))
    winners=(hg.sigmoid()+moe.expert_bias).topk(moe.k,-1).indices
    return dict(y=y,source=src,inp=inp,tot=tot,shared=shared,routed=tot-shared,hg=hg,winners=winners,post=y+tot)
def cross(n,src,gate):
    hook=n.ffn.gates[9].register_forward_hook(lambda *_:gate['hg'])
    try:total=n.ffn(src['inp'],9,2)
    finally:hook.remove()
    return total-src['shared']
def output(p,x,y,sem):
    if not sem:return torch.stack([nll(x,y),x.argmax(-1).float()],-1)
    t=x[:,0];v=t.log_softmax(-1)
    return torch.cat([t.gather(-1,y),v.gather(-1,y),t.argmax(-1)[:,None]],-1)
def scales(p,x,z,cal,a,b):
    ra=x.std(-1,keepdim=True)/z.std(-1,keepdim=True)
    return dict(scale=z*ra,orient=x/ra,newcal=x*cal[a],oldcal=z*cal[b],bias=z+cal['avg'+a]-cal['avg'+b])
def compare(p,u,v,k,cal,y,sem):
    a,b=k
    q=final9(p,u,u);r=final9(p,v,v)
    if a=='A':assert (q['post']-p.h9).abs().mean()<1e-4
    paths={(1,1):q['routed'],(0,0):r['routed'],(1,0):cross(p.n,q,r),(0,1):cross(p.n,r,q)}
    qr=final9(p,u,v);rq=final9(p,v,u)
    set1=q['winners'];set0=r['winners']
    same=(set1[...,None]==set0[:,None,:]).any(-1).float().mean(-1).reshape(u.shape[:2])
    res={k+'_overlap':same}
    states=dict(current=qr['post'],history=rq['post'],
                onF=r['y']+q['tot'],offF=q['y']+r['tot'],
                old=r['post'],new=q['post'])
    for pattern in powers:
        h=q if 'H' in pattern else r;s=q if 'S' in pattern else r
        states['f'+pattern]=h['y']+s['shared']+paths[(int('I' in pattern),int('G' in pattern))]
    for name,state in states.items():res[k+'_'+name]=output(p,p.logits(state),y,sem)
    for name,t in scales(p,p.logits(q['post']),p.logits(r['post']),cal,a,b).items():
        res[k+'_'+name]=output(p,t,y,sem)
    return res
def run(n,f,case,cal,tag):
    dest=out/f'{case}_response_{tag}.npz'
    if dest.exists():return
    sem=tag.startswith(('action','direct'))
    if sem:
        mode,j=tag.split('_');ts=load(mode,int(j))
        data=gpu([t['ids'] for t in ts]);labels=gpu([t['labels'] for t in ts])
    else:data=gpu(getdata(tag))
    bs=64 if sem else 24
    sets=[]
    for j,x in enumerate(data.split(bs)):
        if sem:
            p=Matrix(n,f,x,gpu([[136]]*len(x)),j==0)
            y=labels[j*bs:j*bs+len(x)]
        else:p,y=panel(n,f,x,j==0)
        s=branches(p)
        z=dict(target=y)
        for name in ['DE','AB']:z.update(compare(p,*[s[t] for t in name],name,cal,y,sem))
        sets.append(npdict(z))
        if j%12==0:print(case,tag,j,peak(),flush=True)
    ref=np.load(out/f'{case}_{"sem" if sem else "bridge"}_{tag}.npz')
    z=merge(dest,sets)
    for path in ['DE','AB']:
        for name,code,t in [('new','fHSIG',path[0]),('old','fz',path[1])]:
            val=z[path+'_'+name][...,:8] if sem else z[path+'_'+name][...,0]
            chk=z[path+'_'+code][...,:8] if sem else z[path+'_'+code][...,0]
            gold=ref[t][...,:8] if sem else ref['ce_'+t]
            assert abs(val-chk).mean()<.001 and abs(val-gold).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case);cal=cal_norm(n,f,case)
        for t in sys.argv[2:]:run(n,f,case,cal,t)

