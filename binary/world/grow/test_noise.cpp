#include "noise.h"
#include <cassert>
#include <iostream>

namespace nz = world::grow::noise;
using Panel = std::vector<nz::Profile>;
static Panel groups(unsigned n,unsigned m,unsigned mass) {
    Panel x(n);
    for (unsigned i=0;i<n;++i) x[i][i/m]=mass;
    return x;
}

int main() {
    // Identical profiles have one constant mode, never a grouping decision.
    auto all=nz::partition(groups(16,16,32768));
    assert(all.k==1 && all.strength==0 && !nz::reproduced(all,all));
    // Two equally sized blocks with a nonzero off-block affinity. The two
    // nonzero eigenvalues of W are 1 and ((4096-455)/(4096+455))^2.
    auto pair=nz::partition(groups(10,5,1));
    constexpr unsigned g=65536ull*3641*3641/(4551*4551);
    assert(pair.k==2 && pair.strength<=g && pair.strength+1>=g);
    auto renamed=pair;
    for (auto& id:renamed.ids) id=1-id;
    assert(nz::reproduced(pair,renamed));
    renamed.ids[0]=1-renamed.ids[0];
    assert(!nz::reproduced(pair,renamed));
    auto large=groups(15,5,32768);
    auto three=nz::partition(large);
    assert(three.k==3 && three.strength>=65535);
    for (unsigned i=0;i<15;++i) assert(three.ids[i]==i/5);
    for (unsigned i=0;i<15;++i) {
        large[i][i/5]-=i;
        large[i][255]=i;
    }
    auto noisy=nz::partition(large);
    assert(nz::reproduced(three,noisy) && noisy.strength>32768 && noisy.strength<three.strength);
    auto sparse=nz::partition(groups(10,6,32768));
    assert(sparse.k==2 && sparse.strength==0);
    assert(!nz::partition(Panel(16)).k);
    assert(!nz::partition(groups(9,3,8)).k);
    assert(!nz::partition(groups(17,6,8)).k);
    assert(!nz::partition(groups(16,8,32769)).k);
    large[0][0]--;
    assert(!nz::partition(large).k);
    assert(!nz::cutoff({{123,true}}));
    assert(!nz::cutoff({{0,false}}));
    assert(nz::cutoff({{17,true},{3,false},{0,false},{65536,true}})==20);
    // Two thresholds have equal 2*FPR+FNR. Prefer the higher threshold.
    assert(nz::cutoff({{1,false},{20,true},{20,false}})==65556);
    std::cout<<"noise fixtures passed\n";
}
