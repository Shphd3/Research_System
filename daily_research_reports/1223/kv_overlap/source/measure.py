from geometry import *
import hashlib,json
S=O.parent/'1222_stage_write'
def angle():
    # Independent MMLU and web fits. Keep head indices fixed across all comparisons.
    z=dict(np.load(O/'maps.npz'))
    rows=[]
    for panel in ['m24','main','hold']:
        if panel!='m24':
            files=sorted(S.glob(panel+'_proj*.npz'))
            assert len(files)==(12 if panel=='main' else 8)
            g={};sm={};n=0
            for file in files:
                with np.load(file) as a:
                    for t in W[1:]:
                        k=a[f'basis_K{t}'].transpose(1,0,2,3).reshape(4,-1,128).astype('f8')
                        g[t]=g.get(t,0)+k.swapaxes(-2,-1)@k
                        sm[t]=sm.get(t,0)+k.sum(1)
                    n+=k.shape[1]
        for old,t in zip(W,W[1:]):
            if panel=='m24':p=z[f'pc{t}'];m=z[f'mu{t}']
            else:
                m=sm[t]/n
                p=principal(g[t]-n*m[:,:,None]*m[:,None,:])
            m=m/np.linalg.norm(m,axis=1,keepdims=True)
            for label,j in [('hi',0),('lo',4)]:
                u=z[f'{label}{t}']
                d=np.square(z[f's{t}'][:,j:j+4]).mean(1)
                cp=np.square(p.swapaxes(1,2)@u).sum((1,2))/4
                mp=np.square(m[:,None]@u).sum((1,2))
                for h in range(4):
                    rows.append(dict(panel=panel,earlier=old,writer=t,head=h,part=label,aligned=d[h],pop_pc8=cp[h],mean_capture=mp[h]))
    save('common',rows)
def assess():
    root=O.parent/'1220_pair/d384'
    bucket=root/'input/tok_bucket.npy'
    assert hashlib.sha256(bucket.read_bytes()).hexdigest()==json.loads((root/'run_base/config.json').read_text())['data_sha256'][bucket.name]
    buckets=np.load(bucket)
    assert np.bincount(buckets).tolist()==[153,3313,16066,17758,13014]
    results=[];records=[]
    for tag in ['main','hold']:
        a=dict(np.load(O/f'{tag}_q.npz'))
        bins=buckets[a['y']]
        N,T=bins.shape
        assert T==32 and N=={'main':384,'hold':256}[tag]
        assert np.array_equal(a['y'],np.load(S/(tag+'.npz'))['ids'][:,-32:])
        boot=np.random.default_rng(122307).multinomial(N,np.ones(N)/N,size=5000)
        def estimate(x,mask):
            num=(x*mask).sum(1);den=mask.sum(1)
            return num.sum()/den.sum(),(boot@num)/(boot@den)
        def add(summary,n,aa,bb,d,bs):
            l,h=np.quantile(bs,[.025,.975])
            results.append(dict(**summary,targets=n,first=aa,second=bb,difference=d,lo=l,hi=h))
        for t in range(1,10):
            for x,y in ([('hi','lo'),('pc','rnd')] if t in [2,3] else [('hi','lo')]):
                for metric in ['q','tv','kl','delta','scale']:
                    first=a[f'{t}_{x}_{metric}'].astype('f8');second=a[f'{t}_{y}_{metric}'].astype('f8')
                    base=dict(panel=tag,docs=N,layer=t,writer=[0,1,2,2,4,4,4,7,7,7][t],pair=x+'-'+y,metric=metric)
                    stats={}
                    subsets={'all':bins>=0}
                    if metric in ('delta','tv','kl'):subsets.update({'head':bins==0,'low':bins>=3})
                    for name,mask in subsets.items():
                        na,ba=estimate(first,mask);nb,bb=estimate(second,mask)
                        stats[name]=(na,nb,ba-bb)
                        add(dict(**base,group=name),int(mask.sum()),na,nb,na-nb,ba-bb)
                    if 'low' in stats:
                        (r,s,u),(i,j,v)=stats['low'],stats['head']
                        add(dict(**base,group='low_minus_head'),int(((bins>=3)|(bins==0)).sum()),r-i,s-j,(r-s)-(i-j),u-v)
                    if metric=='delta':
                        for z,(a1,a2) in enumerate(zip(first.mean(1),second.mean(1))):
                            records.append(dict(panel=tag,doc=z,layer=t,pair=x+'-'+y,first=a1,second=a2,difference=a1-a2))
    save('reads',results);save('doc_delta',records)
if __name__=='__main__':
    angle();print('basis comparisons done',flush=True)
    for i in range(45):
        if (O/'hold_q.npz').exists():break
        time.sleep(2)
    assess();print('read checks complete')
