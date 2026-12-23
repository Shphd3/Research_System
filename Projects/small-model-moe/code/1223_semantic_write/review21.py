"""After scoring, directly check the prompt challenge with the prespecified G1/G3 contrast.
This arithmetic audit uses only archived predictions. It is not a new primary test.
"""
from check21 import J,G,rwt,gap,one,near
from statcommon import writecsv
import numpy as np
def record(step,ask,scope,metric,v,cov=1):
    u,v=np.array(v)[0],np.array(v)[1:]
    l,h=np.quantile(v,[.025,.975])
    return dict(step=step,prompt=ask,scope=scope,metric=metric,n_families=256,weight=cov,mean=u,l95=l,h95=h)
def both():
    out=[]
    w=np.vstack([np.full(256,1/256),rwt(8)])
    for s in (3000,6000):
        rawC=[]
        for md in ['plain','fill']:
            f=np.load(J/f'format_{s}_{md}_action.npz')
            m=gap(f,'ref')
            v=gap(f,'new')-gap(f,'old')
            a=w@v.mean(1)
            for j in (0,2):
                near(a[0,j],float(one('format_effects',step=s,mode=md,score='full',quantity='margin',level=j+1)['mean']))
                out.append(record(s,md,'all','G'+str(j+1),a[:,j]))
            rawC.append(a[:,2]-a[:,0])
            out.append(record(s,md,'all','G3-G1',rawC[-1]))
            mass=np.zeros(len(w))
            u=np.zeros((len(w),2))
            ix=np.digitize(m[...,::2],[-4,-2,-1,0,1,2,4])
            for bin in range(8):
                ind=(ix==bin)
                n=w@ind.mean(1)
                b=w@(ind*v[...,::2]).mean(1)
                shared=np.min(n,axis=-1)
                mass+=shared
                u+=shared[:,None]*b/np.maximum(n,1e-13)
            u/=mass[:,None]
            for nm,q in [('G1',u[:,0]),('G3',u[:,1]),('G3-G1',u[:,1]-u[:,0])]:
                rec=record(s,md,'matched',nm,q,mass[0]);out.append(rec)
                if md=='plain':
                    r=one('matched',model='full',step=s,layer=6,mode='plain',level=nm,measure='benefit_KF',subset='all')
                    for k in ('mean','l95','h95'):near(rec[k],float(r[k]))
                    near(rec['weight'],float(r['coverage']))
            if md=='plain':
                nm=gap(f,'b2')-gap(f,'b5')
                out.append(record(s,md,'prompt_at_fixed_body','G3_names_minus_rest',w@nm[...,2].mean(1)))
        out.append(record(s,'plain_minus_fill','all','G3-G1',rawC[0]-rawC[1]))
    for r in out:
        if 'G3-' in r['metric'] or 'names' in r['metric']:
            print(r['step'],r['prompt'],r['scope'],r['metric'],*(round(r[k],5)for k in ('weight','mean','l95','h95')))
    writecsv('prompt_audit.csv',out)
if __name__=='__main__':both()
