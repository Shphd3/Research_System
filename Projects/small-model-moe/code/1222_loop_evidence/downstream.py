"""L9 response clamped one update at a time relative to A. Added states only for D vs E."""
from bridge import *
from tasks import load
from qualify import select
def downstream(p,salt):
    ya,sa=p.stage9(p.h8)
    w=ya-p.h8;f=p.h9-ya
    old=p.project(7,p.xn7,p.r7)
    draws=same(rnglike(p.ao,96000+salt),p.ao)
    hs=dict(A=p.h8,B=p.fo+p.ffn(8,p.fo,p.s),C=p.d,D=p.fo,E=p.z,
            scale=same(p.z,p.fo),rnd=p.z+draws,rndState=same(p.z+draws,p.fo),last=p.z+old,lastEq=p.z+same(old,p.ao),
            rot=same(p.fo,p.z))
    states={};audit={'off':norm(p.ao)[...,0],'norm_base':norm(p.z)[...,0],'norm_written':norm(p.fo)[...,0],
                     'cos_last':cos(old,p.ao),'cos_x':cos(p.z,p.fo)}
    for k,h in hs.items():
        y,s=p.stage9(h)
        states[k]=y+p.ffn(9,y,s)
        if k in 'ABCDE':
            states['noA'+k]=h+w+p.ffn(9,h+w,s)
            states['noF'+k]=y+f
            states['none'+k]=h+p.r9
            audit['Aresp'+k]=norm(y-h-w)[...,0];audit['Fresp'+k]=norm(states[k]-y-f)[...,0]
    return states,audit
def down(n,f,case,tag):
    dest=out/f'{case}_down_{tag}.npz'
    if dest.exists():return
    sem=tag.startswith(('action','direct'))
    if sem:
        mode,j=tag.split('_'); tasks=load(mode,int(j))
        data=gpu([e['ids'] for e in tasks]);labs=gpu([e['labels'] for e in tasks])
    else:data=gpu(getdata(tag))
    parts=[]
    bs=64 if sem else 32
    for i,x in enumerate(data.split(bs)):
        if sem:
            p=Matrix(n,f,x,gpu([[136]]*len(x)),i==0)
            y=labs[i*bs:i*bs+len(x)]
        else:p,y=panel(n,f,x,i==0)
        states,audit=downstream(p,i)
        if sem:z={'s_'+k:select(p,h,y) for k,h in states.items()}
        else:z=observe(p,y,states)
        parts.append(npdict(dict(**audit,**z)))
        if i%16==0:print(case,tag,i,peak(),flush=True)
    z=merge(dest,parts)
    if sem:
        ref=np.load(out/f'{case}_sem_{tag}.npz')
        for k in 'ABCDE':assert abs(ref[k][:,:8]-z['s_'+k][:,:8]).mean()<.001
    else:
        ref=np.load(out/f'{case}_bridge_{tag}.npz')
        for k in 'ABCDE':
            for j,m in [('',''),('none','clamp')]:
                assert abs(z['ce_'+j+k]-ref['ce_'+m+k]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for t in sys.argv[2:]:down(n,f,case,t)

