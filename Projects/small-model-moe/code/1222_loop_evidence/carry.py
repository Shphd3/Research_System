"""P7: fixed recipient at L9, cross the answer state and the query producing the new pre-gate read."""
from replay import *
from qualify import select
def batch(p,labels):
    i=torch.arange(len(p.z),device=p.z.device)
    states=dict(A=p.h8,B=p.fo+p.ffn(8,p.fo,p.s),C=p.d,D=p.fo,E=p.z)
    ws={};post={};checks={}
    new=p.stage9(p.h8)[0]-p.h8
    orig=p.h9-p.h8
    def from_r(u,xn,src,r):
        z=u+p.project(9,xn,r)
        return z+p.ffn(9,z,src)
    for key,u in states.items():
        other=u[i^8]
        xn=[];src=[];reads=[]
        for v in [u,other]:
            s=p.s+[unit_rms(v)]
            a=p.an(9,v,s)
            r=native_sdpa(p.project_q(9,a),p.k,p.v,p.m9)
            xn.append(a);src.append(s);reads.append(r)
        for h,x in enumerate([u,other]):
            for b in [0,1]:
                post[key+str(h)+str(b)]=from_r(x,xn[h],src[h],reads[b])
            y=x+new
            post[key+'att'+str(h)]=y+p.ffn(9,y,src[h])
            post[key+'all'+str(h)]=x+orig
        checks['norm_'+key]=norm(u)[:,0,0]
        delta=other-u
        checks['magnitude_'+key]=norm(delta)[:,0,0]
        ws[key+'norm']=same(other,u)
        for name,d in [('par',2),('animal',4)]:
            shift=u[i^d]-u
            assert norm(shift).min()>1.e-7
            ws[key+name]=u+same(shift,delta)
            checks[name+'length_'+key]=norm(ws[key+name]-u)[:,0,0]
            assert (checks[name+'length_'+key]-checks['magnitude_'+key]).abs().max()<.0001
    post.update(p.finish_many(ws))
    z={k:select(p,h,labels) for k,h in post.items()}
    return {**z,**checks}
def run(n,f,case,tag):
    path=out/(case+'_carry_'+tag+'.npz')
    meta=json.loads((out/(tag+'.json')).read_text())
    assert len(meta)==768
    for i,item in enumerate(meta):
        donor=meta[i^8];assert donor['t']==1-item['t'] and item['q']==donor['q'] and donor['labels']==item['labels']
        b=106+item['order']*11
        assert donor['ids'][:b]==item['ids'][:b] and donor['ids'][b+11:]==item['ids'][b+11:]
        assert meta[i^4]['t']==item['t'] and meta[i^4]['q']==item['q'] and meta[i^4]['l']!=item['l']
        assert meta[i^2]['t']==item['t'] and meta[i^2]['phrase']!=item['phrase']
    if not path.exists():
        batches=[]
        for i in range(0,len(meta),64):
            examples=meta[i:i+64];x=gpu([item['ids'] for item in examples])
            p=Matrix(n,f,x,gpu([[x.shape[1]-1]]*len(x)),i==0)
            batches.append(npdict(batch(p,gpu([item['labels'] for item in examples]))))
        merge(path,batches)
    with np.load(path) as z:
        mx=[]
        pool=[(np.load(out/f'{case}_native_{tag}.npz'),{'A':'answer'})]
        for schema in ['sem','cross']:
            file=out/f'{case}_{schema}_{tag}.npz'
            if file.exists():pool.append((np.load(file),{k:k for k in 'ABCDE'}))
        for ref,mp in pool:
            for k,r in mp.items():
                if r in ref.files and ref[r].shape==z[k+'00'].shape:
                    mx.append(abs(z[k+'00'][:,:8]-ref[r][:,:8]).mean())
        assert len(mx)>0 and max(mx)<.001,mx
        print('OK',case,tag,len(mx),max(mx),peak(),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

