// Reuse E08 sampler, public update and reference implementation unchanged.
#define main e08_main
#include "../1214_v5_bridge/finite.cpp"
#undef main
#include <fstream>
#include <cassert>
using Row=array<double,2>;
using Table=array<Row,10>;
constexpr double root=18.371173070873837; // sqrt(337.5)
struct Moment{
    double m=0,v=0;
    double step(double g,int opt,double corr){
        if(!opt)return g;
        if(opt==2){m=.95*m+g;return g+.95*m;}
        m=.9*m+.1*g; v=.95*v+.05*g*g;
        return m*corr/(sqrt(v)+1e-8*sqrt_bias);
    }
    static thread_local double sqrt_bias;
};
thread_local double Moment::sqrt_bias;
void muon(Table& x){
    double n=0;
    for(auto r:x)n+=r[0]*r[0]+r[1]*r[1];
    for(auto&r:x)for(auto&u:r)u/=sqrt(n)+1e-7;
    // X (a I + b X^T X + c (X^T X)^2)
    for(int k=0;k<5;k++){
        double p=0,q=0,s=0;
        for(auto r:x){p+=r[0]*r[0];q+=r[0]*r[1];s+=r[1]*r[1];}
        constexpr double a=3.4445,b=-4.775,c=2.0315;
        double u=a+b*p+c*(p*p+q*q),v=q*(b+c*(p+s)),w=a+b*s+c*(s*s+q*q);
        for(auto&r:x)r={u*r[0]+v*r[1],v*r[0]+w*r[1]};
    }
    for(auto&r:x)for(auto&u:r)u*=.2*sqrt(10.);
}
struct Config{string id;int opt,pre;double power,lq,lv;};
struct Sim {
    Config z;
    State s;
    Moment mom[5][N],shared[9];
    int count=0,hit=0,clips=0,first=0;
    double worst=0,peak=0,dq=0,dv=0;
    bool bad=false;
    double pre[9],post[9];
    Sim(Config cfg):z(cfg){
        for(int e=0;e<9;e++){pre[e]=z.pre?10*e+1:1;post[e]=pow(10*e+1,z.power);}
    }
    double step(Batch const& b,int t,double corr,bool logging){
        auto &Q=s.w[0],&R=s.w[1],&K=s.w[2],&F=s.w[3],&V=s.w[4];
        double loss=0;
        worst=0;
        for(int e=0;e<9;e++){
            Table d[2];double vg[10],total=0,limit=1;
            for(int r=0;r<10;r++){
                int i=e*10+r;
                double a=1./(1+exp(A-(Q[i]*K[i]+R[i]*F[i])*.01)),x=2*a-1;
                if(logging)loss+=b.same[i]*log1p(exp(V[i]))-b.hit1[i]*V[i]+
                                 b.opp[i]*log1p(exp(V[i]*x))-b.hit2[i]*V[i]*x;
                double g1=b.same[i]/(1.+exp(-V[i]))-b.hit1[i];
                double g2=b.opp[i]/(1.+exp(-V[i]*x))-b.hit2[i];
                double gm=2*a*(1-a)*V[i]*g2/B*pre[e]*root/100.;
                vg[r]=(g1+g2*x)/B*pre[e];total+=vg[r];
                for(int j=0;j<4;j++)d[j/2][r][j%2]=mom[j][i].step(gm*s.w[j^2][i],z.opt,corr);
            }
            double lq=root*z.lq*post[e],lv=z.lv*post[e];
            for(int k=0;k<2;k++){
                if(z.opt==2)muon(d[k]);
                for(int r=0;r<10;r++){
                    int i=e*10+r,j=2-2*k;
                    double x=s.w[j][i],y=s.w[j+1][i],u=d[k][r][0],v=d[k][r][1];
                    double move=lq*sqrt(u*u+v*v),cap=.1*sqrt(x*x+y*y);
                    if(move>cap)limit=min(limit,cap/move);
                }
            }
            clips+=limit<1;
            double bg=sqrt(.1)*shared[e].step(sqrt(.1)*total,z.opt!=0,corr);
            for(int r=0;r<10;r++){
                int i=e*10+r;
                for(int j=0;j<4;j++){
                    double u=lq*limit*d[j/2][r][j%2];
                    s.w[j][i]-=u;if(t==1)dq+=u*u;
                }
                double u=lv*(sqrt(.9)*mom[4][i].step(sqrt(.9)*vg[r],z.opt!=0,corr)+bg);
                V[i]-=u;if(t==1)dv+=u*u;
                double y=V[i]*(2/(1+exp(A-(Q[i]*K[i]+R[i]*F[i])*.01))-1);
                double risk=.5*(log1p(exp(V[i]))+log1p(exp(y))-q[i]*(V[i]+y))-entropy[i];
                if(!isfinite(risk)){bad=true;return loss;}
                worst=max(worst,risk);
            }
        }
        if(worst<=.010){if(!first)first=t;if(++count==100)hit=t-99;}else count=0;
        return loss;
    }
};
int main(int argc,char**argv){
    if(argc!=7)return 2;
    prepare();
    ifstream in(argv[1]);Config z;vector<Config> cfg;
    while(in>>z.id>>z.opt>>z.pre>>z.power>>z.lq>>z.lv)cfg.push_back(z);
    assert(cfg.size() && in.eof());
    int start=atoi(argv[2]),seeds=atoi(argv[3]),limit=atoi(argv[4]),trace_on=atoi(argv[6]);
    string dir=argv[5];
    #pragma omp parallel for schedule(dynamic)
    for(int seed=start;seed<start+seeds;seed++){
        Random rng(seed);State common,reference;Tracker rt;vec zero[5]={};double zeros[5]={};
        vector<Sim> runs;for(auto c:cfg)runs.emplace_back(c);
        FILE *out=fopen((dir+"/"+to_string(seed)+".csv").c_str(),"wx");assert(out);
        fprintf(out,"id,seed,T,first,stop,public_max,worst,clips,qk1,v1,bad\n");
        FILE *trace=nullptr;
        if(trace_on){trace=fopen((dir+"/"+to_string(seed)+".trace").c_str(),"wx");assert(trace);}
        int active=runs.size();
        double peak=0;
        for(int t=1;t<=limit && active;t++){
            Random replay=rng;Batch b;b.sample(rng);
            bool keep=trace_on&&(t<=3||t%100==0);
            double common_loss=0;
            if(keep)for(int k=0;k<C;k++){
                double c=common.x[k/N][k%N],a=std::log(99.);
                common_loss+=b.pos[k]*log1p(exp(c+a))+b.neg[k]*log1p(exp(c-a))
                             -b.yes[k]*c;

            }
            if(keep){
                for(int n=0;n<B;n++){
                    uint64_t x=replay.pull();unsigned z=((x>>32)*1125ULL)>>32;
                    if(z<900 && ((z&1)^(uint32_t(x)<42949673U)))common_loss-=((z&1)?1:-1)*std::log(99.);
                }
            }
            double rc=rc_update(b,common,zero,zeros,zero[4]);peak=max(peak,rc);
            Moment::sqrt_bias=sqrt(1-pow(.95,t));double corr=Moment::sqrt_bias/(1-pow(.9,t));
            for(auto &r:runs){
                if(r.hit||r.bad)continue;
                double tail_loss=r.step(b,t,corr,keep);
                if(r.z.id=="ref" && t<=100){
                    update(b,reference,{"rates",A,0,0,0,true,true,true,1,1},rt,t,rc);
                    for(int j=0;j<5;j++)for(int i=0;i<N;i++)
                        assert(abs(r.s.w[j][i]-reference.w[j][i])<1e-9);
                }
                if(keep)fprintf(trace,"%s,%d,%.12g,%.12g,%.12g\n",r.z.id.c_str(),t,(common_loss+tail_loss)/B,r.worst,rc);
                r.bad|=!(rc<=.001);
                if(r.hit||r.bad||t==limit){
                    fprintf(out,"%s,%d,%d,%d,%d,%.12g,%.12g,%d,%.12g,%.12g,%d\n",r.z.id.c_str(),seed,r.hit,r.first,t,peak,r.worst,r.clips,sqrt(r.dq),sqrt(r.dv),r.bad);
                    fflush(out);active--;
                }
            }
        }
        fclose(out);if(trace)fclose(trace);
    }
}
