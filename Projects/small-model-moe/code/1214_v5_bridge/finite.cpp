// V5. Effective coordinates theta and public logits x=sqrt(450)c.
// Independent implementation using 64-bit random numbers; no previous random tape.
#include <array>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
using namespace std;
constexpr int N=90,C=450,B=8192;
constexpr double D=337.5, A=-.0159403839;
constexpr int L=14;
constexpr double eps[L]={.020,.015,.0125,.010,.009,.008,.0075,.007,.006,.005,.004,.003,.002,.001};
using vec=array<double,N>;
double eta,H;
vec q,entropy;
struct Random {
    uint64_t a,b;
    static inline uint64_t init(uint64_t &s){
        uint64_t z=(s+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    Random(uint64_t seed){a=init(seed);b=init(seed);}
    static inline uint64_t rot(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
    inline uint64_t pull(){
        // xoroshiro128++ 1.0
        uint64_t x=a,y=b,z=rot(x+y,17)+x;
        y^=x; a=rot(x,49)^y^(y<<21);b=rot(y,28);
        return z;
    }
};
int alias2[N];uint64_t prob[N];uint32_t qfix[N];
void prepare(){
    vec p;vector<int>sm,bg;
    H=0.;for(int i=0;i<N;i++)H+=1./(i+1);
    eta=.1*H/.2;
    for(int i=0;i<N;i++){
        double beta=1+.4*(((37*(i+1)+45)%90)-45)/45.;
        q[i]=1/(1+exp(-beta));entropy[i]=log(1+exp(beta))-q[i]*beta;
        qfix[i]=uint32_t(q[i]*2147483648.);
        p[i]=90./((i+1)*H);
        (p[i]<1?sm:bg).push_back(i);
        alias2[i]=i;prob[i]=1ULL<<32;
    }
    while(!sm.empty() && !bg.empty()){
        int i=sm.back(),j=bg.back();sm.pop_back();bg.pop_back();
        prob[i]=uint64_t(p[i]*4294967296.);alias2[i]=j;
        p[j]+=p[i]-1.;(p[j]<1?sm:bg).push_back(j);
    }
}
struct Batch {
    int pos[C],neg[C],yes[C],same[N],opp[N],hit1[N],hit2[N];
    void sample(Random &r){
        memset(this,0,sizeof(Batch));
        for(int j=0;j<B;j++){
            uint64_t x=r.pull(),cat=(x>>32)*1125ULL;
            unsigned u=uint32_t(x),z=cat>>32;
            if(z<900){
                unsigned l=z>>1,h=z&1;
                pos[l]+=h;neg[l]+=1-h;yes[l]+=h^(u<42949673U);
            }else{
                uint64_t k=(cat-(900ULL<<32))*2/5;
                int i=k>>32;
                if(uint32_t(k)>=prob[i])i=alias2[i];
                int sign=u>>31,hit=(u&0x7fffffffU)<qfix[i];
                same[i]+=1-sign;opp[i]+=sign;hit1[i]+=(1-sign)*hit;hit2[i]+=sign*hit;
            }
        }
    }
};
struct State { // rows in order Q0,Q1,dK0,dK1,V
    vec w[5],x[5],ex[5];
    State(){for(int j=0;j<5;j++){w[j].fill(j==0||j==3||j==4);x[j].fill(0.);ex[j].fill(1.);}}
};
struct Arm{
    string name;
    double A0,kq,kk,kv;
    bool qgrp,vgrp,boost;
    double aq,av;
};
struct Trace {double worst,common;int32_t index,clips;};
struct Tracker{
    int w1[L]={},w100[L]={},consec[L]={},limit=0,bad=0;
    double maxrc=0.;
    bool done=false;
    vector<Trace> records;
    void read(int t,double mx,double c,int idx,int clips){
        if(!(mx<50 && c<50 && mx>=-1e-9 && c>=-1e-9))abort();
        maxrc=max(maxrc,c);
        if(c>.001&&!bad)bad=t;
        records.push_back({mx,c,idx,clips});limit=t;
        for(int j=0;j<L;j++){
            if(bad||mx>eps[j]){consec[j]=0;continue;}
            if(!w1[j])w1[j]=t;
            if(++consec[j]==100&&!w100[j])w100[j]=t-99;
        }
        done=w100[L-1]||bad;
    }
};
inline double rc_update(const Batch&b,State&s,const vec (&tail)[5],const double (&root)[5],const vec &ownv){
    double rc=0;
    for(int j=0;j<5;j++){
        const double l=root[j],c=sqrt(450.),d=sqrt(j==4?1.:337.5);
        #pragma omp simd reduction(+:rc)
        for(int i=0;i<N;i++){
            const int k=j*N+i;
            double a=s.ex[j][i];
            double inc=-eta*C/B*(b.pos[k]*99.*a/(1+99.*a)+b.neg[k]*a/(99.+a)-b.yes[k]);
            s.x[j][i]+=inc+(j==4?ownv[i]:tail[j][i])*(c*l/d);
            s.w[j][i]+=tail[j][i]+inc*(d*l/c);
            double m=exp(s.x[j][i]);s.ex[j][i]=m;
            rc+=log(1.+.0099*(m+1./m-2.));
        }
    }
    return rc/(2*C);
}
inline void update(const Batch&b,State&s,const Arm&z,Tracker&track,int t,double uncoupled_rc){
    vec gm,gv,ownv,tail[5];double k[5]={sqrt(z.kq),sqrt(z.kq),sqrt(z.kk),sqrt(z.kk),sqrt(z.kv)};
    auto &Q=s.w[0],&R=s.w[1],&K=s.w[2],&F=s.w[3],&V=s.w[4];
    #pragma omp simd
    for(int i=0;i<N;i++){
        double m=(Q[i]*K[i]+R[i]*F[i])*.01-z.A0;
        double a=1./(1.+exp(-m)),x=2*a-1;
        double g1=b.same[i]/(1.+exp(-V[i]))-b.hit1[i];
        double g2=b.opp[i]/(1.+exp(-V[i]*x))-b.hit2[i];
        gm[i]=2*a*(1-a)*V[i]*g2/B;
        gv[i]=(g1+g2*x)/B;
    }
    int clips=track.records.empty()?0:track.records.back().clips;
    int nq=z.qgrp?10:N,nv=z.vgrp?10:N;
    for(int i=0;i<N;i+=nq){
        double a=eta*(z.qgrp&&z.boost?i+1:1)*z.aq*D/100.;
        double high=0;for(int h=i;h<i+nq;h++)high=max(high,abs(gm[h]));
        if(a*high>.1){a=.1/high;clips++;}
        for(int h=i;h<i+nq;h++){
            double t0=-a*gm[h];
            tail[0][h]=t0*K[h];tail[1][h]=t0*F[h];
            tail[2][h]=t0*Q[h];tail[3][h]=t0*R[h];
        }
    }
    for(int i=0;i<N;i+=nv){
        double a=eta*(z.vgrp&&z.boost?i+1:1)*z.av,total=0;
        for(int h=i;h<i+nv;h++)total+=gv[h];
        for(int h=i;h<i+nv;h++){ownv[h]=-a*gv[h];tail[4][h]=-a*(.9*gv[h]+.1*total);}
    }
    double rc=uncoupled_rc;
    if(z.kq||z.kk||z.kv)rc=rc_update(b,s,tail,k,ownv);
    else for(int j=0;j<5;j++)for(int i=0;i<N;i++)s.w[j][i]+=tail[j][i];
    vec risk;
    #pragma omp simd
    for(int i=0;i<N;i++){
        double m=(Q[i]*K[i]+R[i]*F[i])*.01-z.A0;
        double v=V[i],u=v*(2/(1+exp(-m))-1);
        risk[i]=.5*(log(1+exp(v))+log(1+exp(u))-q[i]*(u+v))-entropy[i];
    }
    int idx=max_element(risk.begin(),risk.end())-risk.begin();
    track.read(t,risk[idx],rc,idx+1,clips);
}
static void save(const string&path,const void* data,size_t n){
    FILE *fd=fopen(path.c_str(),"wb"); if(!fd||fwrite(data,1,n,fd)!=n)abort();fclose(fd);
}
int main(int argc,char**argv){
    if(argc!=6)return 1;
    static_assert(sizeof(double)==8 && sizeof(int)==4 && sizeof(Trace)==24 && sizeof(State)==10800);
    string path=argv[1];int seeds=atoi(argv[2]),limit=atoi(argv[3]),start=atoi(argv[4]);
    double ids[4];FILE* fi=fopen(argv[5],"r");
    if(!fi||fscanf(fi,"%lf %lf %lf %lf",&ids[0],&ids[1],&ids[2],&ids[3])!=4)return 2;
    fclose(fi);
    prepare();
    vector<Arm> arms={
        {"D",A,.65,.65,.65,false,false,false,1,1},
        {"M",0,0,0,0,true,true,true,1,1},
        {"Vhalf",0,0,0,0,true,true,true,1,.5},
        {"QKhalf",0,0,0,0,true,true,true,.5,1},
        {"QKonly",0,0,0,.65,true,false,true,1,1},
        {"Vonly",A,.65,.65,0,false,true,true,1,1},
        {"isolate",A,0,0,0,false,false,false,1,1},
        {"groups",A,0,0,0,true,true,false,1,1},
        {"rates",A,0,0,0,true,true,true,1,1},
        {"D_event",A,ids[0],ids[0],ids[0],false,false,false,1,1},
        {"D_proxy",A,ids[1],ids[2],ids[3],false,false,false,1,1},
        {"bothhalf",0,0,0,0,true,true,true,.5,.5}};
    const int w=(int)arms.size();
    FILE* controls=fopen((path+"/arms.csv").c_str(),"w");
    fprintf(controls,"arm,A,kq,kk,kv,qgroup,vgroup,boost,aq,av,base_eta\n");
    for(auto&r:arms)fprintf(controls,"%s,%.15g,%.15g,%.15g,%.15g,%d,%d,%d,%.15g,%.15g,%.15g\n",r.name.c_str(),r.A0,r.kq,r.kk,r.kv,r.qgrp,r.vgrp,r.boost,r.aq,r.av,eta);
    fclose(controls);
    double t0=omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for(int s=start;s<start+seeds;s++){
        Random rng(s);
        string prefix=path+"/"+to_string(s)+"_";
        vector<State>state(w);vector<Tracker>track(w);
        State common;
        double zeros[5]={};vec noTail[5]={};
        uint64_t nC=0,nP=0,nS=0,ns[N]={},hs[N]={};int t=1;
        for(auto&tr:track)tr.records.reserve(limit);
        for(;t<=limit;t++){
            Batch b;b.sample(rng);
            for(int i=0;i<N;i++){ns[i]+=b.same[i]+b.opp[i];hs[i]+=b.hit1[i]+b.hit2[i];nS+=b.same[i];}
            for(int i=0;i<C;i++){nC+=b.pos[i]+b.neg[i];nP+=b.yes[i];}
            double rc=rc_update(b,common,noTail,zeros,noTail[4]);
            if(t<=3||t==101)save(prefix+to_string(t)+".batch",&b,sizeof b);
            int active=0;
            for(int l=0;l<w;l++){
                if(track[l].done)continue;
                update(b,state[l],arms[l],track[l],t,rc);
                if(t<=3||t==100||t==101||t==10000){
                    State snap=state[l];
                    if(!arms[l].kq&&!arms[l].kk&&!arms[l].kv)for(int j=0;j<5;j++){snap.x[j]=common.x[j];snap.ex[j]=common.ex[j];}
                    save(prefix+arms[l].name+"_"+to_string(t)+".state",&snap,sizeof(State));
                }
                active+=!track[l].done;
            }
            if(!active)break;
        }
        t=min(t,limit);string filename=prefix+"thresholds.csv";
        FILE *f=fopen(filename.c_str(),"w");
        fprintf(f,"seed,arm,eps,first,start,confirm,final,bad_at,worst_public,clips_at_010,clips\n");
        for(int i=0;i<w;i++){
            Tracker&h=track[i];
            save(prefix+arms[i].name+".trace",h.records.data(),sizeof(Trace)*h.records.size());
            for(int j=0;j<L;j++){
                int startwin=h.w100[j],confirm=startwin?startwin+99:0;
                fprintf(f,"%d,%s,%.5g,%d,%d,%d,%d,%d,%.15g,%d,%d\n",s,arms[i].name.c_str(),eps[j],h.w1[j],startwin,confirm,h.limit,h.bad,h.maxrc,h.w100[3]?h.records[h.w100[3]+98].clips:-1,h.records.back().clips);
            }
        }
        fclose(f);
        f=fopen((prefix+"counts.csv").c_str(),"w");
        fprintf(f,"seed,t,c,positive_c,same,i,tail,hit\n");
        uint64_t sum=nC;
        for(int j=0;j<N;j++){
            fprintf(f,"%d,%d,%lu,%lu,%lu,%d,%lu,%lu\n",s,t,nC,nP,nS,j+1,ns[j],hs[j]);sum+=ns[j];
        }
        fclose(f);
        if(sum!=uint64_t(t)*B)abort();
        printf("seed %d steps %d D,M,V/2 eps .01 %d %d %d max Cp %.7f wall %.1f\n",s,t,track[0].w100[3],track[1].w100[3],track[2].w100[3],track[0].maxrc,omp_get_wtime()-t0);
        fflush(stdout);
    }
    return 0;
}
