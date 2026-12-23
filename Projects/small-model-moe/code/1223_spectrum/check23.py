"""Recompute the main point estimates with explicit stratum loops."""
from stats23 import *
import hashlib,json
def audit():
    for q in json.load(open(L/'assets.json'))['assets']:
        h=hashlib.sha256()
        with open(q['locations'][0]['path'],'rb') as f:
            for a in iter(lambda:f.read(1<<23),b''): h.update(a)
        assert h.hexdigest()==q['identity']['file_sha256']
    x=np.load(os.environ['XW']+'/pages.npy')
    bucket=np.load(Z.parent/'1220_pair/d384/input/tok_bucket.npy')[x[:,97:]]
    def estimate(d,q,left,right,n):
        z=[]
        for j in range(11):
            r=(q>=j)&((q<j+1)|(j==10))
            u=d[r&left];v=d[r&right]
            if min(len(u),len(v))>=n:z.append((u.mean()-v.mean(),min(len(u),len(v))))
        return np.average(np.array(z)[:,0],weights=np.array(z)[:,1])
    for s in ('6000','3000'):
        w=np.load(Z/f'read{s}_web.npz');p=np.load(Z/f'path{s}.npz')
        for mode in ['web','plain','fill']:
            with np.load(Z/f'read{s}_{mode}.npz') as buf:
                for k in buf.files:assert np.isfinite(buf[k]).all(),k
                for t in ts:
                    for g in ('ref',*groups):assert buf[f'{t}_{g}'].shape==((512,32) if mode=='web' else (3072,2))
                if mode=='web':continue
                for t in [3,6,9]:
                    m=(buf[f'{t}_LL'].astype(float)-buf[f'{t}_SL']).reshape(256,2,3,2,2)
                    v=m[...,0]-m[...,1]
                    res=(v[:,:,2]-v[:,:,0]).mean()
                    rec=next(r for r in get(mode+s) if r['level']=='topic-subject' and r['group']=='SL-LL' and r['t']==str(t))
                    assert abs(res-float(rec['mean']))<1e-10
        for t in [3,6,9]:
            result=estimate(w[f'{t}_SL'].astype(float)-w[f'{t}_LL'],w[f'{t}_ref'],bucket>=3,bucket==0,20)
            rec=next(r for r in get('web'+s) if r['metric']=='low-high' and r['style']=='matched' and r['group']=='SL-LL' and r['t']==str(t))
            assert abs(result-float(rec['mean']))<1e-10
        rep=np.stack([np.max(x[:,:i]==x[:,i,None],axis=1) for i in range(97,129)],axis=1);assert np.array_equal(rep,p['repeat'])
        for gp in ('LL','SS','SL','rnd'):
            result=estimate((p[f'9_{gp}'].astype(float)-w['9_ref'])-(p[f'8_{gp}'].astype(float)-w['8_ref']),w['8_ref'],(bucket>=3)&rep,(bucket>=3)&~rep,10)
            rec=next(r for r in get('path'+s) if r['freq']=='low' and r['t']=='9-8' and r['group']==gp and r['metric']=='loss' and r['slice']=='contrast')
            assert abs(result-float(rec['mean']))<1.e-10
        if s=='6000':
            assert x[415,-1]==33805 and list(np.flatnonzero(x[415,:-1]==33805))==[74,93,111]
            for t in ['8','9']:
                q=(415,31);j=p[t+'_refmass'][q]
                print('ISS',s,t,'mass',j,j-p[t+'_LL_drop'][q],'prob',np.exp(-w[t+'_ref'][q]),np.exp(-p[t+'_LL'][q]))
        print(s,'OK 3 modes x 6 readers x 6 conditions. All primary contrasts and 4 post hoc path interactions reproduced to 1e-10')
if __name__=='__main__':audit()
