"""Two question recipients crossed with two query donors. Prefix identical within each same-history pair."""
from product16 import sets,rel
from bridge import *
from qualify import select
def batch(p,y,o,shift):
    i=torch.arange(len(o),device=p.z.device)
    pos=torch.arange(p.k.size(2),device=p.z.device)[None,None,None,:]
    offset=pos-((97 if shift else 106)+11*o)[:,None,None,None]
    word=(offset>=2)&(offset<10);span=(offset>=0)&(offset<11)
    hist=(pos<128);rest=hist&~span
    a=p.att[8]
    h=(a*hist).sum(-1,True)
    def hybrid(raw):
        m=(raw*span).sum(-1,True)/(raw*hist).sum(-1,True)
        fun={'full':raw,'hist':a*(~hist)+h*rel(raw*hist),
             'word':a*(~word)+(a*word).sum(-1,True)*rel(raw*word),
             'slot':a*(~span)+(a*span).sum(-1,True)*rel(raw*span),
             'amt':a*(~hist)+h*(m*rel(a*span)+(1-m)*rel(a*rest))}
        return fun
    reads={}
    for nm,mask in [('own',0),('other',1),('phrase',2),('alt',3)]:
        for t in [7,8]:
            q=p.q[t][i^mask]
            r=hybrid(att(q,p.k,p.m8))
            for label,w in r.items():
                assert abs(w.sum(-1)-1).max()<2e-6
                reads[label+str(t)+nm]=read(w,p.v)
    dx=i^8
    kf=torch.where(word.transpose(-1,-2),p.k[dx],p.k)
    vf=torch.where(word.transpose(-1,-2),p.v[dx],p.v)
    for t in [7,8]:
        for label,qq,k,v in [('K',p.q[t],kf,p.v),('V',p.q[t],p.k,vf),('KV',p.q[t],kf,vf),
                             ('Q',p.q[t][dx],p.k,p.v),('QKV',p.q[t][dx],kf,vf)]:
            w=hybrid(att(qq,k,p.m8))['word'];reads['wrong'+str(t)+label]=read(w,v)
        rr=p.v.clone()
        jj=(97 if shift else 106)+11*o+2
        idx=jj[:,None,None,None]+torch.arange(8,device=o.device)[None,None,:,None]
        idx=idx.expand(-1,4,-1,rr.size(-1))
        rr.scatter_(2,idx,rr.gather(2,idx).roll(4,2))
        reads['wrong'+str(t)+'mis']=read(hybrid(p.att[t])['word'],rr)
    states={}
    for group in chunks(reads,8):states.update(p.swap8(group))
    # current question donor only changes current output gate vector, or historical FFN mixer at L8
    for lim in ['full','word']:
        for t in ['7','8']:
            r=reads[lim+t+'own']
            for kind in ['g','hist','post']:
                if kind=='post':
                    # keep new input state, use a matched write conditioned on the opposite problem, no latent FFN donor
                    write=p.project(8,p.xn,r)[i^1]
                else:write=p.project(8,p.xn[i^1] if kind=='g' else p.xn,r)
                v=p.z+write
                src=[x[i^1] for x in p.s] if kind=='hist' else p.s
                states[kind+lim+t]=v+p.ffn(8,v,src)
    z=p.finish_many(states,block=8)
    return npdict({'out_'+k:select(p,h,y) for k,h in z.items()})
def run(n,f,case,tag):
    path=out/f'{case}_receiver_{tag}.npz'
    if path.exists():return
    arr=[]
    for k,p,y,o in sets(n,f,tag):
        arr.append(batch(p,y,o,'shift' in tag))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(path,arr)
    ref=np.load(out/f'{case}_core_{tag}.npz')
    for key,refkey in [('full8own','A'),('full7own','8reuse'),('word7own','8old'),('word8other','8qother'),('slot7own','8fullslot')]:
        assert abs(z['out_'+key][:,:8]-ref['out_'+refkey][:,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

