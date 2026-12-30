#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace world::jepa {

using Inputs=std::array<uint32_t,5>;

// Conditional laws over target representation bits. The group ordinal never
// enters a feature. It separates evidence and bounds the influence of long
// recordings on block discovery and on the forward trust decision.
struct Predictor {
private:
    using u32=uint32_t;
    using u64=uint64_t;
    using i64=int64_t;
    using Law=std::array<u32,32>;
    static constexpr unsigned width=160,none=width,unit=65536;
    static constexpr unsigned rows=8,capacity=512,words=rows*capacity/64;
    static constexpr u32 ceiling=1u<<28;
    static void check(bool ok) {
        if(!ok) throw std::runtime_error("invalid predictor state");
    }
    static void put(std::ostream& out,u64 x) {
        char b[8];
        for(unsigned i=0;i<8;++i) b[i]=char((x>>(8*i))&255);
        out.write(b,8);
        check(bool(out));
    }
    static u64 get(std::istream& in,u64 max=UINT64_MAX) {
        unsigned char b[8];
        in.read(reinterpret_cast<char*>(b),8);
        check(bool(in));
        u64 v=0;
        for(unsigned i=0;i<8;++i) v|=u64(b[i])<<(8*i);
        check(v<=max);
        return v;
    }
    static u64 mix(u64 x) {
        x+=0x9e3779b97f4a7c15ull;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
        x=(x^(x>>27))*0x94d049bb133111ebull;
        return x^(x>>31);
    }
    static unsigned readBit(const Inputs& x,unsigned b) {
        return (x[b/32]>>(b%32))&1u;
    }
    static u32 probability(u64 num,u64 den) {
        return u32(std::clamp<u64>((num+den/2)/den,1,unit-1));
    }
    struct Count {
        u32 n=0,ones=0;
        void add(unsigned y) {
            if(n==ceiling) { n/=2;ones/=2; }
            ++n;ones+=y;
        }
        u32 prior() const {return probability(u64(ones+1)*unit,n+2);}
        u32 smooth(u32 parent) const {
            return probability(u64(ones)*unit+8ull*parent,n+8);
        }
        bool interchangeable(const Count& other) const {
            return n>=4 && other.n>=4 && u64(ones)*other.n==u64(other.ones)*n;
        }
        void save(std::ostream& o) const {put(o,n);put(o,ones);}
        void load(std::istream& in) {n=u32(get(in,ceiling));ones=u32(get(in,n));}
    };
    struct Split {
        unsigned a=none,b=none;
        std::array<Count,4> spelling{};
        bool valid() const {return a!=none;}
        unsigned key(const Inputs& x) const {
            return readBit(x,a)+(b==none?0:2*readBit(x,b));
        }
        unsigned size() const {return b==none?2:4;}
        // Only pool leaf spellings with exactly equal empirical response
        // probabilities for this bit and this parent. The original rows
        // survive. A distinguishing observation can undo the identification.
        u32 pooled(unsigned k,u32 parent) const {
            Count sum=spelling[k];
            for(unsigned i=0;i<size();++i)
                if(i!=k && spelling[k].interchangeable(spelling[i])) {
                    sum.n+=spelling[i].n;sum.ones+=spelling[i].ones;
                }
            return sum.smooth(parent);
        }
        bool same(const Split& s) const {return a==s.a && b==s.b;}
        void save(std::ostream& o) const {
            put(o,a);put(o,b);
            if(valid()) for(unsigned i=0;i<size();++i) spelling[i].save(o);
        }
        void load(std::istream& in) {
            a=unsigned(get(in,none));b=unsigned(get(in,none));
            check(b==none || a<b);
            if(valid()) for(unsigned i=0;i<size();++i) spelling[i].load(in);
        }
    };
    struct Tree {
        Split root;
        std::array<Split,4> child{};
        i64 credit=0,sum=0;
        bool same(const Tree& t) const {
            if(!root.same(t.root)) return false;
            for(unsigned i=0;i<4;++i) if(!child[i].same(t.child[i])) return false;
            return true;
        }
        u32 estimate(const Inputs& x,u32 prior) const {
            unsigned k=root.key(x);
            auto& s=child[k];
            if(s.valid()) return s.pooled(s.key(x),root.spelling[k].smooth(prior));
            Count sumRow=root.spelling[k];
            for(unsigned i=0;i<root.size();++i)
                if(i!=k && !child[i].valid() &&
                   root.spelling[k].interchangeable(root.spelling[i])) {
                    sumRow.n+=root.spelling[i].n;sumRow.ones+=root.spelling[i].ones;
                }
            return sumRow.smooth(prior);
        }
        void observe(const Inputs& x,unsigned y,u32 prior) {
            if(!root.valid()) return;
            i64 truth=i64(y)*unit;
            i64 e0=prior-truth,e1=estimate(x,prior)-truth;
            sum+=(e0*e0-e1*e1)/unit;
            unsigned k=root.key(x);
            root.spelling[k].add(y);
            auto& s=child[k];
            if(s.valid()) s.spelling[s.key(x)].add(y);
        }
        void finish(u32 count) {
            // One mean cost difference per recording. A new tree has zero
            // credit and must beat the prior on later observations.
            credit+=sum/count-credit/64;
            sum=0;
        }
        void save(std::ostream& o) const {
            root.save(o);
            for(auto& s:child) s.save(o);
            put(o,u64(credit+(1ll<<24)));put(o,u64(sum+(1ll<<50)));
        }
        void load(std::istream& in,u32 count) {
            root.load(in);
            for(unsigned i=0;i<4;++i) {
                child[i].load(in);
                check(!child[i].valid() || (root.valid() && i<root.size()));
            }
            credit=i64(get(in,1ull<<25))-(1ll<<24);
            sum=i64(get(in,1ull<<51))-(1ll<<50);
            check(sum>=-i64(count)*unit && sum<=i64(count)*unit);
            check(root.valid() || (!credit && !sum));
        }
    };
    struct Sample {
        Inputs x{};
        u32 y=0;
        void save(std::ostream& o) const {for(auto v:x) put(o,v);put(o,y);}
        void load(std::istream& in) {
            for(auto& v:x) v=u32(get(in,UINT32_MAX));
            y=u32(get(in,UINT32_MAX));
        }
    };
    struct Panel {
        std::array<Sample,rows> sample{};
        u32 count=0;
        unsigned size() const {return std::min(count,rows);}
        void save(std::ostream& o) const {
            put(o,count);
            for(unsigned i=0;i<size();++i) sample[i].save(o);
        }
        void load(std::istream& in) {
            count=u32(get(in,UINT32_MAX));
            for(unsigned i=0;i<size();++i) sample[i].load(in);
        }
    };
    using Bits=std::array<u64,words>;
    struct Screen {
        std::array<Bits,width> fields{};
        std::array<Bits,32> target{};
        Bits all{};
        unsigned n=0;
        explicit Screen(const std::vector<Panel>& sample) {
            for(auto& p:sample) for(unsigned i=0;i<p.size();++i) {
                auto& r=p.sample[i];
                unsigned j=n/64;
                u64 m=1ull<<(n%64);
                all[j]|=m;
                for(unsigned b=0;b<width;++b)
                    if(readBit(r.x,b)) fields[b][j]|=m;
                for(unsigned b=0;b<32;++b)
                    if((r.y>>b)&1u) target[b][j]|=m;
                ++n;
            }
        }
        // Four times the empirical Brier improvement in Q12 units. The
        // constant parent term cancels. No floating point normalization.
        static i64 score(Count c) {
            i64 diff=2*i64(c.ones)-c.n;
            return c.n?4096*diff*diff/c.n:0;
        }
        static Count minus(Count x,Count y) {return {x.n-y.n,x.ones-y.ones};}
        Split best(const Bits& mask,unsigned bit) const {
            Split win;
            unsigned nw=(n+63)/64;
            Count parent;
            for(unsigned j=0;j<nw;++j) {
                parent.n+=__builtin_popcountll(mask[j]);
                parent.ones+=__builtin_popcountll(mask[j]&target[bit][j]);
            }
            if(parent.n<48 || parent.ones<4 || parent.n-parent.ones<4) return win;
            i64 high=score(parent);
            std::array<Count,width> ones{};
            std::array<unsigned,width> visible{};
            unsigned used=0;
            for(unsigned a=0;a<width;++a) {
                auto& c=ones[a];
                for(unsigned j=0;j<nw;++j) {
                    u64 yes=fields[a][j]&mask[j];
                    c.n+=__builtin_popcountll(yes);
                    c.ones+=__builtin_popcountll(yes&target[bit][j]);
                }
                Count zero=minus(parent,c);
                if(c.n<4 || zero.n<4) continue;
                visible[used++]=a;
                auto value=score(c)+score(zero)-14*4096;
                if(value>high) {high=value;win={a,none,{zero,c,{}, {}}};}
            }
            // Every jointly supported pair competes. Neither bit has to win
            // the singleton test, so pure joint effects need no marginal cue.
            for(unsigned i=0;i<used;++i) for(unsigned k=i+1;k<used;++k) {
                unsigned a=visible[i],b=visible[k];
                Count both;
                for(unsigned j=0;j<nw;++j) {
                    u64 v=fields[a][j]&fields[b][j]&mask[j];
                    both.n+=__builtin_popcountll(v);
                    both.ones+=__builtin_popcountll(v&target[bit][j]);
                }
                Count aOnly=minus(ones[a],both),bOnly=minus(ones[b],both);
                Count neither=minus(minus(parent,ones[a]),bOnly);
                auto value=score(neither)+score(aOnly)+score(bOnly)+score(both)-30*4096;
                if(value>high) {
                    high=value;win={a,b,{neither,aOnly,bOnly,both}};
                }
            }
            return win;
        }
        Tree learn(unsigned bit) const {
            Tree t;
            t.root=best(all,bit);
            if(!t.root.valid()) return t;
            for(unsigned k=0;k<t.root.size();++k) {
                auto c=t.root.spelling[k];
                if(c.n<96 || c.ones<4 || c.n-c.ones<4) continue;
                Bits where=all;
                for(unsigned j=0;j<(n+63)/64;++j) {
                    auto a=fields[t.root.a][j];
                    where[j]&=(k&1)?a:~a;
                    if(t.root.b!=none) {
                        auto b=fields[t.root.b][j];
                        where[j]&=(k&2)?b:~b;
                    }
                }
                t.child[k]=best(where,bit);
            }
            return t;
        }
    };
    std::array<Count,32> marginal{};
    std::array<std::array<Tree,2>,32> trees{};
    std::vector<Panel> sample;
    Panel current;
    u64 seen=0,completed=0,refreshes=0;
    u32 group=0;

    void finishGroup() {
        for(auto& pair:trees) for(auto& t:pair) t.finish(current.count);
        ++completed;
        u64 slot=completed<=capacity?completed-1:mix(completed)%completed;
        if(slot<capacity) {
            if(slot==sample.size()) sample.push_back(current);
            else sample[size_t(slot)]=current;
        }
        current=Panel{};
        if(completed!=16 && completed!=64 && completed!=256 &&
           completed!=512 && completed%1024!=0) return;
        Screen data(sample);
        if(data.n<48) return;
        ++refreshes;
        for(unsigned bit=0;bit<32;++bit) {
            auto t=data.learn(bit);
            auto& pair=trees[bit];
            if(!t.root.valid() || t.same(pair[0]) || t.same(pair[1])) continue;
            auto& replace=!pair[0].root.valid()?pair[0]:
                          !pair[1].root.valid()?pair[1]:
                          pair[0].credit<=pair[1].credit?pair[0]:pair[1];
            replace=t;
        }
    }
public:
    void observe(const Inputs& x,u32 target,u32 source) {
        check(seen<UINT64_MAX && (!seen || source>=group));
        if(seen && source!=group) finishGroup();
        group=source;
        check(current.count<UINT32_MAX);
        for(unsigned bit=0;bit<32;++bit) {
            unsigned y=(target>>bit)&1u;
            auto& m=marginal[bit];
            for(auto& t:trees[bit]) t.observe(x,y,m.prior());
            m.add(y);
        }
        ++seen;
        auto n=++current.count;
        // Only the count of group boundaries matters. Renaming every
        // recording while preserving its order leaves the sample unchanged.
        u64 i=n<=rows?n-1:mix((completed<<32)|n)%n;
        if(i<rows) current.sample[size_t(i)]={x,target};
    }
    void observe(const Inputs& x,u32 target) {
        check(seen<=UINT32_MAX);
        observe(x,target,u32(seen));
    }
    Law prior() const {
        Law q;
        for(unsigned bit=0;bit<32;++bit) q[bit]=marginal[bit].prior();
        return q;
    }
    Law predict(const Inputs& x) const {
        Law q=prior();
        for(unsigned bit=0;bit<32;++bit) {
            auto& pair=trees[bit];
            auto& t=pair[pair[1].credit>pair[0].credit?1:0];
            if(t.credit<=0) continue;
            u64 c=u64(t.credit);
            q[bit]=probability(c*t.estimate(x,q[bit])+4096ull*q[bit],c+4096);
        }
        return q;
    }
    void save(std::ostream& out) const {
        put(out,1);put(out,seen);put(out,completed);put(out,refreshes);put(out,group);
        current.save(out);put(out,sample.size());
        for(auto& p:sample) p.save(out);
        for(auto& m:marginal) m.save(out);
        for(auto& pair:trees) for(auto& t:pair) t.save(out);
    }
    void load(std::istream& in) {
        Predictor p;
        check(get(in)==1);
        p.seen=get(in);p.completed=get(in,UINT32_MAX);
        p.refreshes=get(in,p.completed);p.group=u32(get(in,UINT32_MAX));
        p.current.load(in);
        check((p.seen==0)==(p.current.count==0) &&
              p.completed<=p.group && p.completed+p.current.count<=p.seen);
        auto n=get(in,capacity);
        check(n==std::min<u64>(p.completed,capacity));
        p.sample.resize(size_t(n));
        u64 accounted=p.current.count;
        for(auto& r:p.sample) {
            r.load(in);check(r.count);
            accounted+=r.count;
        }
        check(accounted+p.completed-n<=p.seen &&
              (p.completed>capacity || accounted==p.seen));
        const auto expected=p.seen<=ceiling?p.seen:
                            ceiling/2+1+(p.seen-ceiling-1)%(ceiling/2);
        for(auto& m:p.marginal) {
            m.load(in);
            check(m.n==expected);
        }
        for(auto& pair:p.trees) for(auto& t:pair) t.load(in,p.current.count);
        *this=std::move(p);
    }
    void info(std::ostream& out) const {
        unsigned live=0,blocks=0,joint=0,recursive=0;
        for(auto& pair:trees) {
            live+=std::max(pair[0].credit,pair[1].credit)>0;
            for(auto& t:pair) if(t.root.valid()) {
                ++blocks;joint+=t.root.b!=none;
                for(auto& c:t.child) recursive+=c.valid();
            }
        }
        out<<"observations "<<seen<<" groups "<<completed+bool(seen)
           <<" sampled_groups "<<sample.size()<<" refreshes "<<refreshes
           <<" active_bits "<<live<<" candidate_roots "<<blocks
           <<" joint_roots "<<joint<<" refinements "<<recursive<<'\n';
    }
};
} // namespace world::jepa
