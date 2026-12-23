"""P4b. Reassign changes between L7 and L8 by original Value source, keeping a single L8 receiver."""
from parts import *
from qualify import select
from tasks import load
from parts_stats import partition,Table,dump
def factor_slots(p):
    slot=p.slot[7];r7,r8=p.r7,p.r8
    diff=p.att[8]-p.att[7]
    u={t:read(diff,p.raw[t]*slot[...,i:i+1]) for i,t in enumerate([0,1,2,4,7])}
    g0=u[0];mid=u[1]+u[2]+u[4];new=u[7]
    raw=r8[...,:128]-r7[...,:128]
    assert (r8[...,128:]-r7[...,128:]-g0-mid-new).abs().max()<1.e-4
    reads={}
    # codes for shared partition function: O = direct, P = F0, D = middle, T = new V7
    for s in masks:
        a=r7[...,:128]+(raw if 'O' in s else 0)
        b=r7[...,128:]+(g0 if 'P' in s else 0)+(mid if 'D' in s else 0)+(new if 'T' in s else 0)
        reads['fact'+s]=torch.cat((a,b),-1)
    reads['factOPDT']=r8
    # alpha0 constant per query and KV head = arithmetic mean on that query's visible prefix.
    s0=rep(slot[...,0:1])
    av=(p.m8.float()@s0)/(p.m8.sum(-1,True))
    v=av*raw
    reads['flatGain']=without(r8,g0-v)
    reads['flatNorm']=without(r8,g0-same(v,g0))
    # Pure old to new, separately rescale newly added raw and early component at receiver.
    terms={'direct':p.ar-p.project(8,p.xn,reads['factPDT']),'f0':p.ar-p.project(8,p.xn,reads['factODT']),
           'mid':p.ar-p.project(8,p.xn,reads['factOPT']),'v7':p.ar-p.project(8,p.xn,reads['factOPD'])}
    feats={'norm'+k:norm(w)[...,0] for k,w in terms.items()}
    feats.update(cosDirectF=cos(terms['direct'],terms['f0']),cosF7=cos(terms['v7'],terms['f0']),explicitE=(raw-read(diff,p.v0)).abs().mean((1,2,3)))
    hs={}
    for a,b,key in [('direct','f0','dir'),('f0','v7','src')]:
        r=torch.minimum(norm(terms[a]),norm(terms[b]))
        for name in [a,b]:
            step=terms[name]*r/norm(terms[name]).clamp_min(1.e-12)
            state=p.d-step
            hs[key+name]=state+p.ffn(8,state,p.s)
    for group in chunks(reads,8):hs.update(p.swap8(group))
    post=p.finish_many(hs,block=7)
    return post,feats
def stats(bfile,case,name,semantic):
    raw=np.load(bfile);reference=raw['factOPDT']
    z={k:raw[k].astype(float) for k in raw.files if not k.startswith('aux_')}
    if semantic:
        mode,v=name.split('_')
        t=load(mode,int(v))
        labels=np.array([x['t'] for x in t]);ii=np.arange(len(t))
        y={k:a[ii,labels]-a[ii,labels^1] for k,a in z.items()}
        sets={'m':{k:v[::2] for k,v in y.items()},'I':{k:v[::2]-v[1::2] for k,v in y.items()},'logp':{k:a[ii,labels+4][::2] for k,a in z.items()}}
        tab=Table(case,name,24,len(t)//2)
    else:
        tab=Table(case,name,len(reference),reference.size)
        sets={'ce':{k:-v for k,v in z.items()}}
    for k in raw.files:
        if k.startswith('aux_'):tab.add(k,raw[k][::2] if semantic else raw[k])
    for key,w in sets.items():
        A=w['factOPDT'];p=partition(w)
        effects={k:p[s] for k,s in [('direct','O'),('f0','P'),('mid','D'),('v7','T'),('all','all'),('lastDirect','lastO'),('lastF0','lastP'),('lastMid','lastD'),('lastV7','lastT')]}
        effects.update(f0direct=p['P']-p['O'],f0v7=p['P']-p['T'],eq_f0direct=w['dirdirect']-w['dirf0'],eq_f0v7=w['srcv7']-w['srcf0'],
                       flat=A-w['flatGain'],flatNorm=A-w['flatNorm'],bothV0=A-w['factDT'],onlyMidOld=A-w['factOPT'])
        for k,v in effects.items():tab.add(key+'_'+k,v)
    rs=tab.finish()
    dump(f'{case}_origin_{name}.csv',rs)
    print(case,name,' '.join(r['metric']+' %.6f'%r['est'] for r in rs if r['metric'].split('_')[0] in ['m','ce'] and r['metric'].split('_')[1] in ('direct','f0','mid','v7','flat','eq','f0direct')),flush=True)
def run(n,f,case,name,semantic):
    file=out/f'{case}_origin_{name}.npz'
    if file.exists():return stats(file,case,name,semantic)
    values=[]
    if semantic:
        mode,v=name.split('_')
        tasks=load(mode,int(v))
        data=gpu([t['ids'] for t in tasks]);labels=gpu([t['labels'] for t in tasks])
    else:data=gpu(getdata(name))
    block=64 if semantic else 32
    for j,x in enumerate(data.split(block)):
        if semantic:p=Matrix(n,f,x,gpu([[136]]*len(x)),j==0)
        else:p,y=panel(n,f,x,j==0)
        post,feats=factor_slots(p)
        if semantic:z={k:select(p,v,labels[j*block:j*block+len(x)]) for k,v in post.items()}
        else:z={k:p.ce(v,y) for k,v in post.items()}
        z.update({'aux_'+k:v for k,v in feats.items()})
        values.append(npdict(z))
    z=merge(file,values)
    prev=np.load(out/(f'{case}_sem_{name}.npz' if semantic else f'{case}_bridge_{name}.npz'))
    for key,w in [('factOPDT','A'),('factold','B'),('factPDT','reuseV0')]:
        if semantic:mae=np.abs(z[key][:,:8]-prev[w][:,:8]).mean()
        else:mae=np.abs(z[key]-prev['ce_'+w]).mean()
        assert mae<.001,(key,mae)
    stats(file,case,name,semantic)
if __name__=='__main__':
    with torch.no_grad():
        for case in sys.argv[1:]:
            n,f=boot(case)
            for mode in ['action_0','direct_0','action_1','direct_1']:run(n,f,case,mode,True)
            for s in (['web','hold','news'] if case=='base-15259' else ['hold','news']):run(n,f,case,s,False)
            del n,f;torch.cuda.empty_cache()
