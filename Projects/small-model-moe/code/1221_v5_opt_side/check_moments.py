"""Independent NumPy vs C++ check of actual post-step Q,K,V over multiple nonstationary batches."""
from select_grid import out
import subprocess, numpy as np
src=open('simulation.cpp').read().split('int main(')[0]+r'''
int main(){
    prepare();
    for(int opt=1;opt<=2;opt++){
        Sim s({"smoke",opt,0,.5,.002,.004});
        Random rng(7);
        for(int t=1;t<=6;t++){
            Batch b;b.sample(rng);
            Moment::sqrt_bias=sqrt(1-pow(.95,t));
            s.step(b,t,Moment::sqrt_bias/(1-pow(.9,t)),false);
            for(auto a:{b.same,b.opp,b.hit1,b.hit2})for(int i=0;i<N;i++)printf("%d ",a[i]);
            for(auto a:s.s.w)for(auto v:a)printf("%.17g ",v);
        }
    }
}
'''
subprocess.run(['g++','-fopenmp','-x','c++','-','-o',out/'check'],input=src,text=True,check=True)
data=np.fromstring(subprocess.check_output([out/'check']),sep=' ').reshape(2,6,9,9,10)
s=np.sqrt(337.5)
scale=np.sqrt(np.arange(1,91,10)).reshape(9,1)
def sig(x):return 1/(1+np.exp(-x))
for opt,batches in enumerate(data):
    Q=np.zeros((9,10,2)); K=Q.copy()
    Q[:,:,0]=K[:,:,1]=1.
    V=np.ones((9,10))
    moments={}
    for t,b in enumerate(batches,1):
        def delta(g,key):
            m,v=moments.get(key,(0,0))
            if key=='v' or not opt:
                m=.9*m+.1*g; v=.95*v+.05*g**2
                moments[key]=(m,v)
                return (m/(1-.9**t))/(np.sqrt(v/(1-.95**t))+1e-8)
            m=.95*m+g
            moments[key]=(m,0)
            X=g+.95*m
            X/=np.linalg.norm(X,axis=(1,2),keepdims=True)+1e-7
            for _ in range(5):
                A=X@X.transpose(0,2,1)
                X=3.4445*X+(-4.775*A+2.0315*(A@A))@X
            return .2*np.sqrt(10)*X
        n1,n2,y1,y2=b[:4]
        a=sig((Q*K).sum(-1)/100+.0159403839); x=2*a-1
        grad2=n2*sig(V*x)-y2
        gm=(2*a*(1-a)*V*grad2*s/819200)[...,None]
        gv=(n1*sig(V)-y1+x*grad2)/8192
        dQ=delta(gm*K,'Q')*s*.002*scale[...,None]
        dK=delta(gm*Q,'K')*s*.002*scale[...,None]
        norm=lambda z:np.linalg.norm(z,axis=-1)
        f=np.maximum(1,10*np.maximum(norm(dQ)/norm(K),norm(dK)/norm(Q)).max(1))
        Q-=dQ/f[:,None,None];K-=dK/f[:,None,None]
        v=delta(np.c_[gv*np.sqrt(.9),gv.sum(1)*np.sqrt(.1)],'v')
        V-=.004*scale*(np.sqrt(.9)*v[:,:10]+np.sqrt(.1)*v[:,10:])
        np.testing.assert_allclose(np.stack([*Q.transpose(2,0,1),*K.transpose(2,0,1),V]),b[4:],atol=1e-10,rtol=1e-10)
print('6 batches x 450 coordinates x Adam and hybrid passed')
