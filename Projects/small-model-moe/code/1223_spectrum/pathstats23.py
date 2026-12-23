from stats23 import *
def run_control(s):
    p=np.load(Z/f'path{s}.npz');z=np.load(Z/f'read{s}_web.npz')
    x=np.load(os.environ['XW']+'/pages.npy')
    b=np.load(Z.parent/'1220_pair/d384/input/tok_bucket.npy')[x[:,97:]]
    rep=p['repeat'];assert all(np.array_equal((x[:,:j]==x[:,j:j+1]).any(1),rep[:,j-97]) for j in range(97,129))
    refs=np.minimum(z['8_ref'].astype(int),10);out=[]
    for freq,mask in [('low',b>=3),('high',b==0)]:
        kk=[j for j in range(11) if min(((refs==j)&mask&st).sum() for st in (rep,~rep))>=10]
        m=np.stack([(refs==i)&mask&st for i in kk for st in (rep,~rep)],-1)
        wts=(bw@m.sum(1)).reshape(len(bw),-1,2);ww=wts.min(2);ww/=ww.sum(1,keepdims=True)
        L0,L1=wts[0].sum(0).astype(int)
        def agg(y):
            v=bw@(m*y[:,:,None]).sum(1)
            return ((v.reshape(wts.shape)/np.maximum(wts,1))*ww[:,:,None]).sum(1)
        cache={}
        for t in (8,9):
            for g in ('LL','SS','SL','rnd'):
                n=f'{t}_{g}'
                cache[(t,g,'loss')]=agg(p[n].astype(float)-z[f'{t}_ref'])
                cache[(t,g,'drop')]=agg(p[n+'_drop'].astype(float))
                cache[(t,g,'mass')]=agg(p[f'{t}_refmass'].astype(float))
                cache[(t,g,'tv')]=agg(p['tv'].astype(float))
        for t in (8,9,'9-8'):
            for g in ('LL','SS','SL','rnd','LL-SL','LL-rnd','SS-rnd'):
                for key in ('loss','drop','mass','tv'):
                    def diff(k):
                        a=g.split('-')
                        def x(h):return cache[(k,h,key)]
                        return x(a[0]) if len(a)==1 else x(a[0])-x(a[1])
                    v=diff(t) if t!='9-8' else diff(9)-diff(8)
                    for i,tag in enumerate(('repeat','first','contrast')):
                        out.append(dict(step=s,freq=freq,t=t,group=g,metric=key,slice=tag,nrep=L0,nfirst=L1,**conf(v[:,i] if i<2 else v[:,0]-v[:,1])))
    save(f'path{s}',out)
if __name__=='__main__':
    for s in [6000,3000]:
        if (Z/f'path{s}.npz').exists(): run_control(s)
