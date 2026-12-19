// Generate resident sets from causal scores. The incoming token is protected.
// Each position is inserted only at arrival. Resident lists need no discarded state.
#include <vector>
#include <algorithm>
#include <cassert>
extern "C" void masks(int n,int cap,int cumulative,const float *attention, const long *p, long *kept){
    std::vector<long> resident;
    std::vector<double> mass(n,0);
    for (long i=0; i<n; ++i){
        if (p[i]==0) resident.clear();
        for (auto s:resident) mass[s]+=attention[i*n+s];
        if ((int)resident.size()==cap) {
            long oldest_recent=i-cap/2+1;
            auto score=[&](long s) {return cumulative ? mass[s] : (double)attention[i*n+s];};
            int victim=-1;
            for (int j=0; j<cap; ++j) {
                if (resident[j]>=oldest_recent) continue;
                if (victim==-1 || score(resident[j])<score(resident[victim])) victim=j;
            }
            assert(victim>=0);
            resident.erase(resident.begin()+victim);
        }
        resident.push_back(i);
        mass[i]=attention[i*n+i];
        for(int j=0;j<cap;j++) kept[i*cap+j]=(j<(int)resident.size()?resident[j]:i);
    }
}
