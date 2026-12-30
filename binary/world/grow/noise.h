#pragma once
// Repeatability of byte-law partitions. No per-source counts or hidden state here.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace world::grow::noise {
using Profile = std::array<uint32_t,256>;
struct Partition {
    unsigned k=0, strength=0; // Q16. k=0 means unavailable, not a negative example.
    std::vector<unsigned> ids;
};

namespace detail {
using I = __int128_t;
using U = __uint128_t;
using V = std::vector<unsigned>;
constexpr int64_t Q = int64_t{1} << 40;
constexpr unsigned F = 1u << 16;

// Floor sqrt for arguments < 2^128. Divide before multiplying in the test.
inline uint64_t root(U x) {
    U a=0, b=U(1)<<64;
    while (b-a>1) {
        U mid=(a+b)/2;
        if (mid*mid<=x) a=mid;
        else b=mid;
    }
    return uint64_t(a);
}
inline int64_t mag(int64_t x) { return x<0 ? -x : x; }
using Matrix = std::array<std::array<int64_t,16>,16>;

// B = D^(-1/2) M D^(-1/2) for symmetric M. W is similar to B^2.
// Orthogonal Jacobi rotations with t=tan(angle)*Q rounded towards zero.
// Rotate the whole block, INCLUDING any residual off-diagonal. No assumption
// that quantized angles annihilate entries exactly.
inline void rotate(Matrix& a,unsigned n,unsigned p,unsigned q) {
    I x=a[p][p], y=a[q][q], z=a[p][q], delta=y-x;
    I spacing=root(U(delta*delta+4*z*z));
    I t=(2*z*Q)/(delta+(delta<0 ? -spacing : spacing));
    I unit2=I(Q)*Q, norm2=unit2+t*t, norm=root(U(norm2));
    // |t|<=Q. Truncation error of this 2x2 block is <1 Q40 unit.
    a[p][p]=int64_t((x*unit2-2*z*t*Q+y*t*t)/norm2);
    a[q][q]=int64_t((y*unit2+2*z*t*Q+x*t*t)/norm2);
    a[p][q]=a[q][p]=int64_t((z*(unit2-t*t)+(x-y)*t*Q)/norm2);
    for (unsigned i=0;i<n;++i) if (i!=p && i!=q) {
        I u=a[i][p], v=a[i][q];
        a[p][i]=a[i][p]=int64_t((u*Q-v*t)/norm);
        a[q][i]=a[i][q]=int64_t((v*Q+u*t)/norm);
    }
}

inline std::pair<unsigned,unsigned> spectrum(Matrix a,unsigned n) {
    // Initial entry error <1. ||B||=1. Other rotated entries have error
    // <3 units (sqrt rounded down by <1, denominator >=Q, exact rotated
    // magnitude <2Q, division error <1). Each step adds <=3n in norm.
    // n(1+3*1024)<<Q, so this bound also proves ||a||<2Q by induction.
    // All signed intermediates in rotate are bounded by 8 Q^3 < 2^127.
    for (unsigned step=0;step<=1024;++step) {
        unsigned p=0,q=0;
        int64_t off=0;
        for (unsigned i=0;i<n;++i) for (unsigned j=0;j<i;++j)
            if (mag(a[i][j])>off) { p=i; q=j; off=mag(a[i][j]); }
        if (off>8) {
            if (step==1024) return {};
            rotate(a,n,p,q);
            continue;
        }
        // Dropping residuals adds <=n*off. Each squared eigenvalue is
        // within E of its sorted estimate, even when signs reorder.
        I E=I(3)*Q*n*(1+3*step+off);
        std::array<I,16> eig{};
        for (unsigned i=0;i<n;++i) eig[i]=I(a[i][i])*a[i][i];
        std::sort(eig.begin(),eig.end(),std::greater<I>());
        I best=0, runner=0;
        unsigned k=0;
        for (unsigned i=1;i<n;++i) {
            I g=eig[i-1]-eig[i];
            if (g>best) { runner=best; best=g; k=i; }
            else runner=std::max(runner,g);
        }
        if (best-runner<=4*E) return {}; // unresolved largest gap
        return {k,unsigned((best-2*E)*F/(I(Q)*Q))};
    }
    return {};
}

// Returns ||a/na - b/nb||^2 times (na*nb)^2. At most 2^47.
inline uint64_t distance(const Profile& a,const Profile& b,unsigned na=1,unsigned nb=1) {
    uint64_t sum=0;
    for (unsigned f=0;f<256;++f) {
        int64_t d=int64_t(a[f])*nb-int64_t(b[f])*na;
        sum+=uint64_t(d*d);
    }
    return sum;
}
inline std::pair<unsigned,unsigned> gap(const std::vector<Profile>& x) {
    unsigned n=unsigned(x.size());
    Matrix m{};
    std::vector<uint64_t> bandwidth;
    for (unsigned i=0;i<n;++i) {
        std::vector<uint64_t> row;
        for (unsigned j=0;j<n;++j) if (j!=i) {
            m[i][j]=int64_t(distance(x[i],x[j]));
            row.push_back(uint64_t(m[i][j]));
        }
        std::sort(row.begin(),row.end());
        bandwidth.push_back(row[2]);
    }
    std::sort(bandwidth.begin(),bandwidth.end());
    U h=std::max<uint64_t>(1,bandwidth[(n-1)/2]); // h and d^2 <= 2^31
    std::array<uint64_t,16> degree{};
    for (unsigned i=0;i<n;++i) for (unsigned j=0;j<n;++j) {
        U w=h+U(m[i][j]);
        m[i][j]=int64_t(4096*h*h/(w*w));
        degree[i]+=uint64_t(m[i][j]);
    }
    for (unsigned i=0;i<n;++i) for (unsigned j=0;j<n;++j) {
        U w=U(m[i][j])*Q;
        m[i][j]=int64_t(root(w*w/(degree[i]*degree[j])));
    }
    return spectrum(m,n);
}

struct Centers {
    std::array<Profile,16> sum{};
    std::array<unsigned,16> count{};
    void add(unsigned j,const Profile& x) {
        ++count[j];
        for (unsigned f=0;f<256;++f) sum[j][f]+=x[f];
    }
    uint64_t dist(unsigned j,const Profile& x) const {
        return distance(sum[j],x,count[j],1);
    }
};

// Farthest-first followed by Lloyd steps on exact rational means.
// Compare exact squared errors on lcm(1,...,16)^2. No rounded centers.
inline V cluster(const std::vector<Profile>& x,unsigned k) {
    const unsigned n=unsigned(x.size());
    V best;
    U score=0;
    for (unsigned start=0;start<5;++start) {
        Centers c;
        unsigned pick=start*(n-1)/4;
        std::array<uint64_t,16> near;
        near.fill(UINT64_MAX);
        for (unsigned j=0;j<k;++j) {
            c.add(j,x[pick]);
            for (unsigned i=0;i<n;++i)
                near[i]=std::min(near[i],distance(x[i],x[pick]));
            pick=unsigned(std::max_element(near.begin(),near.begin()+n)-near.begin());
        }
        V old, ids(n);
        for (unsigned step=0;step<50;++step) {
            Centers next;
            U total=0;
            for (unsigned i=0;i<n;++i) {
                unsigned r=0;
                uint64_t d=c.dist(0,x[i]);
                for (unsigned j=1;j<k;++j) {
                    uint64_t b=c.dist(j,x[i]);
                    if (b*c.count[r]*c.count[r]<d*c.count[j]*c.count[j]) { d=b; r=j; }
                }
                unsigned scale=720720/c.count[r];
                total+=U(d)*scale*scale;
                ids[i]=r;
                next.add(r,x[i]);
            }
            if (std::find(next.count.begin(),next.count.begin()+k,0)!=next.count.begin()+k) break;
            if (old==ids) {
                V label(k,k);
                unsigned first=0;
                for (auto& id:ids) {
                    if (label[id]==k) label[id]=first++;
                    id=label[id];
                }
                if (best.empty() || total<score || (total==score && ids<best)) {
                    best=ids;
                    score=total;
                }
                break;
            }
            old=ids;
            c=next;
        }
    }
    return best;
}
inline unsigned separation(const std::vector<Profile>& x,unsigned k,const V& ids) {
    Centers c;
    for (unsigned i=0;i<x.size();++i) c.add(ids[i],x[i]);
    unsigned s=F;
    for (unsigned j=0;j<k;++j) {
        unsigned m=c.count[j];
        if (m<5) return 0;
        uint64_t spacing=UINT64_MAX;
        for (unsigned h=0;h<k;++h) if (h!=j) {
            U d=distance(c.sum[j],c.sum[h],m,c.count[h]);
            spacing=std::min(spacing,root(d*F*F)/(m*c.count[h]));
        }
        if (!spacing) return 0;
        std::vector<uint64_t> radii;
        for (unsigned i=0;i<x.size();++i) if (ids[i]==j) {
            U d=U(c.dist(j,x[i]))*F*F;
            uint64_t r=root(d)/m;
            radii.push_back(r+(U(r)*r*m*m<d));
        }
        std::sort(radii.begin(),radii.end());
        unsigned rank=9*(m-1), i=rank/10, f=rank%10;
        uint64_t r90=((10-f)*radii[i]+f*radii[i+1]+9)/10;
        if (r90>=spacing) return 0;
        s=std::min(s,unsigned((spacing-r90)*F/spacing));
    }
    return s;
}
} // namespace detail

inline Partition partition(const std::vector<Profile>& x) {
    if (x.size()<10 || x.size()>16) return {};
    uint64_t mass=0;
    for (const auto& row:x) {
        uint64_t n=0;
        for (auto b:row) n+=b;
        if (!n || n>32768 || (mass && mass!=n)) return {};
        mass=n;
    }
    auto [k,g]=detail::gap(x);
    if (!k) return {};
    if (k==1) return {1,0,std::vector<unsigned>(x.size(),0)};
    auto ids=detail::cluster(x,k);
    if (ids.empty()) return {};
    return {k,std::min(g,detail::separation(x,k,ids)),std::move(ids)};
}

inline bool reproduced(const Partition& a,const Partition& b) {
    if (a.k<2 || a.k!=b.k || a.ids.size()!=b.ids.size() || a.ids.size()>16
        || a.k>a.ids.size()) return false;
    int64_t pairs=0, sameA=0, sameB=0, both=0;
    unsigned seenA=0, seenB=0;
    for (unsigned i=0;i<a.ids.size();++i) {
        if (a.ids[i]>=a.k || b.ids[i]>=b.k) return false;
        seenA|=1u<<a.ids[i]; seenB|=1u<<b.ids[i];
        for (unsigned j=0;j<i;++j) {
            bool p=a.ids[i]==a.ids[j], q=b.ids[i]==b.ids[j];
            ++pairs; sameA+=p; sameB+=q; both+=(p && q);
        }
    }
    if (seenA!=(1u<<a.k)-1 || seenB!=seenA) return false;
    // ARI >= 9/10 with the denominator cleared.
    return 20*(pairs*both-sameA*sameB)>=9*(pairs*(sameA+sameB)-2*sameA*sameB);
}

// Return twice the Q16 threshold. Zero means calibration unresolved.
inline unsigned cutoff(const std::vector<std::pair<unsigned,bool>>& rows) {
    auto v=rows;
    uint64_t pos=0,neg=0;
    for (auto [score,ok]:v) {
        if (score>detail::F) return 0;
        ++(ok ? pos : neg);
    }
    if (!pos || !neg) return 0;
    std::sort(v.begin(),v.end());
    uint64_t fp=neg,fn=0;
    unsigned prev=0, answer=0;
    detail::U best=0;
    for (std::size_t i=0;i<=v.size();++i) {
        unsigned next=i<v.size()?v[i].first:detail::F;
        if (prev!=next) {
            detail::U cost=2*detail::U(fp)*pos+detail::U(fn)*neg;
            if (!answer || cost<=best) { best=cost; answer=prev+next; }
            prev=next;
        }
        if (i<v.size()) { if (v[i].second) ++fn; else --fp; }
    }
    return answer;
}
} // namespace world::grow::noise
