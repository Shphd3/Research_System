"""V1 and V5 are separate objectives. Evaluate the published reductions without simulating a training batch."""
import sys,os,csv,math,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from natural_stream import BASE,WORK,fcsv,sha,dump
HERE=Path(__file__).resolve().parent
V1=HERE.parent/'1211_common_tail_synthetic_overlap'
sys.path.insert(0,str(V1))
from reference import load_config,population_reference,Condition
rank=np.arange(1,91);step=1+10*((rank-1)//10)
p=.20;B=8192;pi=p/rank/np.sum(1/rank);eta=.1/pi[0]
beta=1+.4*((37*rank+45)%90-45)/45
q=expit(beta);entropy=np.logaddexp(0,beta)-beta*q
eb=[.02,.015,.0125,.01,.008,.007,.006,.005,.004,.003,.002]
orig=-.0159403839
def QKM(A,kapq,kapk,kapv,vscale=1,qscale=1,tol=1e-9):
    # The total scales are not divided by (1-kappa) a second time.
    lam=np.array([337.5*(1-kapq)*qscale]*2+[337.5*(1-kapk)*qscale]*2+[(1-kapv)*vscale])
    template=np.array([1.,0.,0.,1.,1.])[:,None]*np.ones((5,len(q)))
    def fun(t,x):
        a,b,c,d,v=x.reshape(5,-1)
        att=expit((a*c+b*d)/100-A)
        y=2*att-1
        e=expit(v*y)-q
        gm=v*att*(1-att)*e
        gv=.5*(expit(v)-q+y*e)
        return (-lam[:,None]*np.stack([gm*c/100,gm*d/100,gm*a/100,gm*b/100,gv])).reshape(-1)
    def risk(x):
        a,b,c,d,v=x.reshape(5,-1)
        u=v*(2*expit((a*c+b*d)/100-A)-1)
        return .5*(np.logaddexp(0,v)-q*v+np.logaddexp(0,u)-q*u)-entropy
    T=70.
    for _ in range(6):
        s=solve_ivp(fun,(0,T),template.ravel(),method='DOP853',rtol=tol,atol=tol*.01,dense_output=True)
        assert s.success
        if risk(s.y[:,-1]).max() < min(eb):break
        T*=2
    grid=np.stack([risk(x) for x in s.y.T])
    # Vectors of independent times in each cluster, using the same dense polynomial per segment.
    # Interpolate by bisection using the dense coefficients for each coordinate.
    times=[]
    thresholds=np.broadcast_to(np.array(eb)[:,None],(len(eb),len(rank)))
    j=np.argmax(grid[:,None,:]<=thresholds[None],axis=0)
    eye=np.arange(len(rank))[None,None,:]+np.arange(5)[:,None,None]*len(rank)
    y0=np.stack([z.y_old for z in s.sol.interpolants])
    coeff=np.stack([z.F for z in s.sol.interpolants],axis=1)
    dt=np.diff(s.t);t0=s.t[:-1]
    a=np.zeros_like(thresholds);b=np.ones_like(a);k=np.maximum(0,j-1)
    for rep in range(36):
        u=.5*(a+b);x=np.zeros((5,)+u.shape)
        for i,f in enumerate(coeff[::-1]):x=(x+f[k,eye])*(u if i%2==0 else (1-u))
        x=x+y0[k,eye]
        Q0,Q1,K0,K1,v=x
        sl=v*(2*expit((Q0*K0+Q1*K1)/100-A)-1)
        val=.5*(np.logaddexp(0,v)-q*v+np.logaddexp(0,sl)-q*sl)-entropy
        a=np.where(val>thresholds,u,a);b=np.where(val>thresholds,b,u)
    cost=np.where(j==0,0,t0[k]+b*dt[k])
    assert (grid[-1]<=min(eb)).all()
    return cost
def version1(out,A,kappas):
    c,cn=load_config(V1/'config.json')
    summary=[]
    for percent in [1,2,5,10]:
        risk=percent/200
        runs=[]
        for name,kap in [('split',0.)]+list(kappas.items()):
            split=name=='split'
            r,states=population_reference(dict(c,risk_target=risk),Condition(name,'M1' if split else 'D10',0 if split else A,kap))
            runs.append(r);del states
        for r in runs[1:]:summary.append(dict(rel_MSE_percent=percent,half_risk=risk,A=A,ref=r['name'],kappa=r['kappa'],shared=r['first_hit_step'],split=runs[0]['first_hit_step'],speed=r['first_hit_step']/runs[0]['first_hit_step']))
    fcsv(out/'v1.csv',summary)
    print('v1',[(x['rel_MSE_percent'],x['shared'],x['split'],round(x['speed'],3)) for x in summary if x['ref']=='rounded'])
def local(out):
    h=q*(1-q);i=89;g=.68-q[i];H=.68*(1-.68);mu=pi[i]*g
    rows=[]
    for name,idx in [('all90',0),('last10',80),('self',89)]:
        factor=np.zeros(90);factor[idx:]=.1;factor[i]=1.
        nu0=np.sum(factor**2*pi*h)
        nu=nu0+pi[i]*g*g-mu**2
        S=B*mu**2/nu
        opt=g*mu/(H*(mu*mu+nu/B))
        gamma=pi[i]+(1-pi[i])/B
        for betaV in [1,.5]:
            etaV=eta*81*betaV
            for eps in [.01,.006,.005,.002]:
                rows.append(dict(scope=name,source_mean=mu,nu0=nu0,nu=nu,signal=S,etaopt=opt,p=pi[i],miss=(1-pi[i])**B,
                    eps=eps,betaV=betaV,etaV=etaV,eta_bound=4*B*pi[i]*eps/(nu0+2*B*pi[i]*eps*h[i]*gamma),
                    stability_bound=2/(h[i]*gamma),floor=etaV*nu0/(2*B*pi[i]*(2-etaV*h[i]*gamma))))
    print('local',rows[8]['signal']/rows[0]['signal'],rows[8]['etaopt']/rows[0]['etaopt'])
    fcsv(out/'v5_local.csv',rows)
def dynamic(settings,out):
    cm=QKM(0,0,0,0)
    m=cm*10*rank/step
    rows=[];detail=[]
    for name,A,kq,kk,kv in settings:
        if kq==kk==kv:
            raw=QKM(A,0,0,0)
            c=raw/(1-kq)
        else:c=QKM(A,kq,kk,kv)
        g=c*rank*10
        for j,eps in enumerate(eb):
            i=int(g[j].argmax());l=int(m[j].argmax())
            rows.append(dict(condition=name,A=A,kq=kq,kk=kk,kv=kv,eps=eps,idxD=i+1,idxM=l+1,TD=g[j,i],TM=m[j,l],G=g[j,i]/m[j,l],allow_kappa_plus_rho_le1=kv+.1<=1))
            if eps==.01:
                for f in range(90):detail.append(dict(condition=name,cluster=f+1,q=q[f],direct=pi[f],Cscaled=c[j,f],Cfree=cm[j,f],TD=g[j,f],TM=m[j,f]))
                print('flow',name,round(g[j,i],2),i+1,round(m[j,l],2),l+1,round(g[j,i]/m[j,l],3))
    fcsv(out/'v5_flow.csv',rows);fcsv(out/'v5_cost.csv',detail)
    if settings[0][0]=='paper':
        z=rows[eb.index(.01)]
        assert abs(z['G']-33.08)<.02 and z['idxD']==84 and z['idxM']==9
        assert abs(z['TD']-66169)<3 and abs(z['TM']-2000)<1
    traj=[]
    for name,A,kq,kk,kv in settings:
        for b,k in zip('QKV',(kq,kk,kv)):
            for t in [0,1,4,16,64,128,256,500,1000,100000]:
                frac=(1-eta*.00792)**t
                keep=1-k+k*frac
                traj.append(dict(condition=name,block=b,t=t,k=k,etaV5=eta,C=.00792,remnant=frac,r_keep=keep,inverse=1/keep))
    fcsv(out/'v5_recovery.csv',traj)
if __name__=='__main__':
    target=WORK/sys.argv[1];target.mkdir()
    line=list(csv.DictReader(open(WORK/'original_gram.csv')))
    a0=[z for z in line if z['model'].startswith('a0')]
    avg=lambda s:float(np.mean([float(z[s]) for z in a0]))
    A=avg('A')
    if len(sys.argv)==2:
        local(target)
        version1(target,A,{'rounded':.65,'mean':avg('kappa'),'event':avg('event')})
        dynamic([('paper',orig,.65,.65,.65)]+[(key,A,k,k,k) for key,k in [('zero',0.),('unrounded',avg('kappa')),('event',avg('event'))]]+[(z['model']+'_'+z['layer']+'_'+key,float(z['A']),*[float(z[key])]*3) for z in line for key in ['kappa','event']],target)
    else:
        stats=WORK/sys.argv[2];avgrows=list(csv.DictReader(open(stats/'a0_avg.csv')))
        keys=[]
        for objective in ['nll','margin']:
            for mode in ['mean_grad','event']:
                for ref in ['qa','copy']:
                    z={r['block']:float(r['estimate']) for r in avgrows if r['ref']==ref and r['mode']==mode and r['objective']==objective and r['relation']=='all'}
                    name='_'.join([objective,mode,ref])
                    keys.extend([(name+'_split',A,z['Q'],z['K'],z['V']),(name+'_joint',A,*[z['QKV']]*3)])
        aa=list(csv.DictReader(open(stats/'A.csv')))
        ac=np.mean([float(z['mean']) for z in aa if z['ref']=='copy' and z['model'].startswith('a0') and z['relation']=='all'])
        keys.extend([(s+'_A_copy',ac,x,y,z) for s,a,x,y,z in keys if 'copy' in s])
        dynamic(keys,target)
