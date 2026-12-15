"""Small deterministic check on the signed effect of dropping only kappa_V. No new optimization."""
from overlap_only import *
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from analytic import QKM,orig,beta,entropy,q,eb
S=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
def run(where):
    c=arms();key=['D_proxy','proxy_noV']
    first=[QKM(orig,*c[k],tol=1.e-11)[eb.index(.01)] for k in key]
    # Flat common-curvature approximation only, no cross-cluster or random terms.
    table=pd.DataFrame(dict(cluster=np.arange(1,91),q=q,beta=beta,base=first[0],noV=first[1]))
    table['start']=table.cluster*10*table.base
    table['start_noV']=table.cluster*10*table.noV
    table['gain']=table.base/table.noV
    i=table.start.idxmax()
    print('worst',i+1,table.start_noV.idxmax()+1,table.iloc[i].to_dict())
    original=pd.read_csv(S/'flow.csv').query("condition=='margin_event_copy_split' & eps==.01").TD.iloc[0]
    assert abs(table.start.iloc[i]-original)<.001
    def sums(h):
        a=expit((h[0]*h[2]+h[1]*h[3])/100-orig)
        v=h[4];x=2*a-1
        gm=v*a*(1-a)*(expit(x*v)-q[i])
        gv=(expit(v)-q[i]+x*(expit(v*x)-q[i]))/2
        z=v*x
        risk=(np.logaddexp(0,v)-q[i]*v+np.logaddexp(0,z)-q[i]*z)/2-entropy[i]
        return a,v,gm,gv,risk
    def path(name):
        wq,wk,wv=c[name]
        def delta(t,y):
            a,v,gm,gv,r=sums(y)
            return -np.array([3.375*(1-wq)*gm*y[2],3.375*(1-wq)*gm*y[3],
                    3.375*(1-wk)*gm*y[0],3.375*(1-wk)*gm*y[1],(1-wv)*gv])
        u=solve_ivp(delta,[0,50.],[1.,0.,0.,1.,1.],method='RK45',rtol=1.e-11,atol=1.e-13,dense_output=True)
        assert u.success
        hit=brentq(lambda t:sums(u.sol(t))[-1]-.01,0.,50.)
        assert abs(hit-first[key.index(name)][i])<1e-6
        return u.sol
    u=[path(k) for k in key];rows=[]
    for t in [0.,2.,5.,10.,15.,20.,25.,first[0][i],first[1][i]]:
        for j in range(2):
            for k in range(2):
                state=np.r_[u[j](t)[:4],u[k](t)[4]]
                a,v,gm,gv,risk=sums(state)
                rows.append(dict(cluster=i+1,phase=t,step=t*(i+1)*10,QK=key[j],V=key[k],a=a,v=v,position_force=-gm,value_force=-gv,risk=risk))
    panel=pd.DataFrame(rows)
    print(panel[(panel.phase==first[0][i])|((panel.phase.isin([0.,5.,10.]))&(panel.QK==panel.V))].round(8).to_string(index=False))
    d=B/where;d.mkdir()
    for k,a in [('per-cluster',table),('states',panel)]:
        txt=a.to_csv(index=False,float_format='%.14g')
        (d/(k+'.csv')).write_text(txt);(S/('v5-feedback-'+k+'.csv')).write_text(txt)
    (d/'verified.json').write_text(json.dumps(dict(cluster=int(i+1),start_reference=original,start_recomputed=table.start.iloc[i],code=sha(Path(__file__))),indent=2))
if __name__=='__main__':run('vFeedback1')
