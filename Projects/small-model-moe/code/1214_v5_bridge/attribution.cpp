#define main archived_main
#include "finite.cpp"
#undef main
struct Row {double base,perfect_position,perfect_value,avg_value,avg_weight,mean_v_err,mean_v_jitter;};
static inline double risk(int i,double centered,double v){
    double u=centered*v;
    return .5*(log(1+exp(v))+log(1+exp(u))-q[i]*(u+v))-entropy[i];
}
int main(int argc,char**argv){
    if(argc!=2)return 1;
    string folder=argv[1];
    prepare();
    vector<Arm> arms={{"M",0,0,0,0,true,true,true,1,1},{"Vhalf",0,0,0,0,true,true,true,1,.5},{"QKhalf",0,0,0,0,true,true,true,.5,1}};
    vec optimal;
    for(int i=0;i<90;++i)optimal[i]=log(q[i]/(1-q[i]));
    #pragma omp parallel for schedule(dynamic)
    for(int s=121301;s<=121332;++s){
        string prefix=folder+"/"+to_string(s)+"_";
        Random rng(s);State common,st[3];Tracker tr[3];double zero[5]={};vec empty[5]={};
        vec vmat[3][100]={},amat[3][100]={},zm[3]={},am[3]={};
        vector<Row> records[3];
        for(int t=1;t<=15000;++t){
            Batch b;b.sample(rng);
            double rc=rc_update(b,common,empty,zero,empty[4]);
            for(int l=0;l<3;l++){
                update(b,st[l],arms[l],tr[l],t,rc);
                if(t==10000)save(prefix+arms[l].name+".weights",st[l].w,sizeof(st[l].w));
                vec *p=st[l].w;Row r={};
                for(int i=0;i<N;++i){
                    double v=p[4][i],a=2./(1+exp(-.01*(p[0][i]*p[2][i]+p[1][i]*p[3][i])))-1.;
                    zm[l][i]+=v-vmat[l][t%100][i];am[l][i]+=a-amat[l][t%100][i];
                    vmat[l][t%100][i]=v;amat[l][t%100][i]=a;
                    if(t<=5000)continue;
                    double vm=zm[l][i]/100.;
                    r.base=max(r.base,risk(i,a,v));
                    r.perfect_position=max(r.perfect_position,risk(i,1.,v));
                    r.perfect_value=max(r.perfect_value,risk(i,a,optimal[i]));
                    r.avg_value=max(r.avg_value,risk(i,a,vm));
                    r.avg_weight=max(r.avg_weight,risk(i,am[l][i]/100.,v));
                    r.mean_v_err+=(v-optimal[i])*(v-optimal[i])/N;
                    r.mean_v_jitter+=(v-vm)*(v-vm)/N;
                }
                if(t>5000)records[l].push_back(r);
            }
        }
        for(int l=0;l<3;l++){
            save(prefix+arms[l].name+".attr",records[l].data(),sizeof(Row)*records[l].size());
            save(prefix+arms[l].name+".check",tr[l].records.data(),sizeof(Trace)*tr[l].records.size());
        }
    }
}
