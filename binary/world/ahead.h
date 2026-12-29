#pragma once
#include "parts.h"

namespace world {

// One observed continuation is shared by all the distant readouts. Keep the
// origin's actual phrase ID, even if the dictionary grows before byte eight.
class Ahead {
public:
    static constexpr unsigned width=8;
    using Laws=std::array<Dist,width>;
private:
    static constexpr unsigned past=128, batch=64, capacity=32;
    using Block=std::array<uint8_t,width>;
    using Prefix=std::array<uint8_t,past>; // newest first
    using Counts=std::array<Row,width-1>;
    struct Example { Prefix x; Block y; };
    struct Window {
        std::vector<Block> data;
        unsigned next=0;
        void add(const Block& block) {
            if(data.size()<capacity) data.push_back(block);
            else { data[next]=block; next=(next+1)%capacity; }
        }
    };
    static void require(bool ok) {
        if(!ok) throw std::runtime_error("invalid future evidence");
    }

    // For a target h steps after the observation, period d needs x[h-d].
    // Both orders are constrained to read the original prefix. Order two
    // also needs x[h-2d]. Compare descriptions on a common measured batch.
    struct Head {
        unsigned delay=0;
        bool linear=false;
        Row errors;
        unsigned offset(const Prefix& x,unsigned h) const {
            if(!delay) return 0;
            auto a=x[delay-h];
            return linear?uint8_t(2*a-x[2*delay-h]):a;
        }
        void update(const Example& e,unsigned h) {
            errors.add(uint8_t(e.y[h-1]-offset(e.x,h)));
        }
        void discover(const std::vector<Example>& sample,unsigned h) {
            static const auto costs=[] {
                std::array<uint32_t,batch+1> c{};
                for(unsigned i=1;i<=batch;++i) c[i]=i*log2q(i);
                return c;
            }();
            auto cost=[&](unsigned d,bool order2) {
                std::array<uint8_t,256> hist{};
                int64_t bits=costs[batch]+(d?(10<<16):0);
                for(const auto& e:sample) {
                    int a=d?e.x[d-h]:0;
                    int predicted=order2?2*a-e.x[2*d-h]:a;
                    auto& n=hist[uint8_t(e.y[h-1]-predicted)];
                    if(!n) bits+=2<<16;
                    bits+=int64_t(costs[n])-costs[n+1];
                    ++n;
                }
                return bits;
            };
            auto best=cost(0,false);
            unsigned lag=0;
            bool second=false;
            for(unsigned d=h;d<past+h;++d) for(unsigned order=1;order<=2;++order) {
                if(order*d>=past+h) break;
                auto score=cost(d,order==2);
                if(score<best) { best=score; lag=d; second=order==2; }
            }
            if(!errors.n || lag!=delay || second!=linear) {
                delay=lag; linear=second; errors=Row{};
                for(auto& e:sample) update(e,h);
            }
        }
        void save(std::ostream& out) const {
            write(out,uint8_t(delay)); write(out,uint8_t(linear)); errors.save(out);
        }
        void load(std::istream& in,unsigned h) {
            delay=read<uint8_t>(in);
            unsigned l=read<uint8_t>(in);
            require(l<=1 && (delay ? delay>=h && delay*(1+l)<past+h : !l));
            linear=l;
            errors=Row::load(in);
            require(errors.n>=batch);
        }
    };
    struct Dynamics {
        uint64_t n=0;
        std::vector<Example> sample;
        std::array<Head,width-1> heads;
        static constexpr unsigned interval=2048;
        unsigned pending() const {
            unsigned phase=n<128?unsigned(n):unsigned((n-128)%interval);
            unsigned start=n<128?128-batch:interval-batch;
            return phase>start?phase-start:0;
        }
        void add(const Example& e) {
            ++n;
            bool publish=n>=128 && (n-128)%interval==0;
            if(n>128) for(unsigned h=2;h<=width;++h) heads[h-2].update(e,h);
            if(publish || pending()) sample.push_back(e);
            if(publish) {
                for(unsigned h=2;h<=width;++h) heads[h-2].discover(sample,h);
                std::vector<Example>().swap(sample);
            }
        }
        void save(std::ostream& out) const {
            write(out,n);
            for(auto& e:sample) {
                for(auto b:e.x) write(out,b);
                for(auto b:e.y) write(out,b);
            }
            if(n>=128) for(auto& head:heads) head.save(out);
        }
        void load(std::istream& in,uint64_t& left) {
            n=read<uint64_t>(in);
            require(n && n<=left);
            left-=n;
            sample.resize(pending());
            for(auto& e:sample) {
                for(auto& b:e.x) b=read<uint8_t>(in);
                for(auto& b:e.y) b=read<uint8_t>(in);
            }
            if(n>=128) for(unsigned h=2;h<=width;++h) {
                heads[h-2].load(in,h);
                require(heads[h-2].errors.n<=n-batch);
            }
        }
    };

    uint64_t observed=0,complete=0;
    std::vector<uint32_t> origins;
    std::vector<Counts> literal=std::vector<Counts>(256);
    std::map<uint16_t,Dynamics> dynamics;
    std::map<uint32_t,Window> windows;

    static uint16_t pair(const Prefix& x) { return uint16_t((x[1]<<8)|x[0]); }
    static uint32_t shorter(const Parts& parts,uint32_t p) {
        return parts.depth(p)<=4?parts.shorter(p):parts.atMost(p,parts.depth(p)/2);
    }
    static void blend(Dist& base,const Row& row,unsigned offset,unsigned trust) {
        base=row.law(base,offset,trust);
    }
public:
    uint64_t observations() const { return observed; }
    uint64_t blocks() const { return complete; }
    void reset() { origins.clear(); }

    // Propose one actually observed continuation. Equal counts are
    // resolved in byte order. No substitution between its coordinates.
    Bytes witness(uint32_t p,const Parts& parts) const {
        for(;p>256;p=shorter(parts,p)) {
            auto it=windows.find(p);
            if(it==windows.end()) continue;
            std::map<Block,unsigned> tally;
            for(auto& b:it->second.data) ++tally[b];
            auto win=std::max_element(tally.begin(),tally.end(),
                [](const auto& a,const auto& b){return a.second<b.second;});
            return Bytes(win->first.begin(),win->first.end());
        }
        return {};
    }

    // Called before appending b to the live state. The rightmost byte
    // completes exactly one window. No partial block enters a fitted row.
    void observe(const State& s,const Parts& parts,uint8_t b) {
        ++observed;
        if(origins.size()==width-1) {
            auto p=origins.front();
            origins.erase(origins.begin());
            if(p) {
                ++complete;
                Example e{};
                for(unsigned i=0;i<width-1;++i) e.y[i]=uint8_t(s.lag(width-2-i));
                e.y.back()=b;
                auto& counts=literal[s.lag(width-1)];
                for(unsigned h=2;h<=width;++h) counts[h-2].add(e.y[h-1]);
                for(;p>256;p=shorter(parts,p)) windows[p].add(e.y);
                if(s.n>=past+width-1) {
                    for(unsigned j=0;j<past;++j) e.x[j]=uint8_t(s.lag(j+width-1));
                    dynamics[pair(e.x)].add(e);
                }
            }
        }
        origins.push_back(s.part);
    }

    // The suffix ladder is shared. Conditional histograms project the
    // SAME observed blocks onto each target, without rolling guesses forward.
    Laws predict(const State& s,const Parts& parts,const Dist& first) const {
        Laws out{};
        out[0]=first;
        auto prior=parts.row(0).law(uniform(),0,16);
        for(unsigned h=2;h<=width;++h) {
            out[h-1]=prior;
            if(s.n) blend(out[h-1],literal[s.lag(0)][h-2],0,16);
        }
        Prefix x{};
        const Dynamics* dyn=nullptr;
        if(s.n>=2) {
            for(unsigned j=0;j<past && j<s.n;++j) x[j]=uint8_t(s.lag(j));
            auto it=dynamics.find(pair(x));
            if(it!=dynamics.end() && it->second.n>=128) dyn=&it->second;
        }
        if(dyn) for(unsigned h=2;h<=width;++h) {
            auto& head=dyn->heads[h-2];
            if(!head.delay) blend(out[h-1],head.errors,0,16);
        }
        std::vector<const Window*> chain;
        for(auto p=s.part;p>256;p=shorter(parts,p)) {
            auto it=windows.find(p);
            if(it!=windows.end()) chain.push_back(&it->second);
        }
        for(auto it=chain.rbegin();it!=chain.rend();++it) {
            Counts counts;
            for(auto& b:(*it)->data)
                for(unsigned h=2;h<=width;++h) counts[h-2].add(b[h-1]);
            for(unsigned h=2;h<=width;++h) {
                auto& row=counts[h-2];
                blend(out[h-1],row,0,2+unsigned(row.hits.size())*2);
            }
        }
        for(unsigned h=2;h<=width;++h) {
            auto& p=out[h-1];
            if(dyn) {
                auto& head=dyn->heads[h-2];
                if(head.delay && (1+unsigned(head.linear))*head.delay-h<s.n)
                    blend(p,head.errors,head.offset(x,h),8+head.errors.n/32);
            }
            p=apportion(UNIT,[&](unsigned i){return p[i];},true);
        }
        return out;
    }

    void save(std::ostream& out) const {
        write(out,observed); write(out,complete);
        write(out,uint8_t(origins.size()));
        for(auto p:origins) write(out,p);
        for(auto& a:literal) for(auto& r:a) r.save(out);
        count(out,dynamics.size());
        for(auto& [key,d]:dynamics) { write(out,key); d.save(out); }
        count(out,windows.size());
        for(auto& [p,w]:windows) {
            write(out,p); write(out,uint8_t(w.data.size())); write(out,uint8_t(w.next));
            for(auto& b:w.data) for(auto v:b) write(out,v);
        }
    }
    static Ahead load(std::istream& in,uint64_t seen,const State& s,const Parts& parts) {
        Ahead a;
        a.observed=read<uint64_t>(in); a.complete=read<uint64_t>(in);
        unsigned ns=read<uint8_t>(in);
        require(a.observed && a.observed<=seen &&
                ns==std::min<uint64_t>({width-1,s.n,a.observed}) && a.complete<=a.observed-ns);
        for(unsigned j=0;j<ns;++j) {
            auto p=read<uint32_t>(in);
            require(p<parts.size() && (p!=0)==(s.n>ns-j) && parts.depth(p)<=s.n-(ns-j));
            a.origins.push_back(p);
        }
        if(ns) require(a.origins.back()==s.previous);
        std::array<uint64_t,width-1> totals{};
        for(auto& arr:a.literal) for(unsigned i=0;i<arr.size();++i) {
            arr[i]=Row::load(in);
            totals[i]+=arr[i].n;
        }
        for(auto n:totals)
            require(n<=a.complete && (n==a.complete || a.complete>(1u<<29)));
        uint64_t left=a.complete;
        auto nd=sizeOf(in,65536);
        while(nd--) {
            auto k=read<uint16_t>(in);
            require(!a.dynamics.count(k));
            a.dynamics[k].load(in,left);
        }
        auto nw=sizeOf(in,parts.size()-257);
        while(nw--) {
            auto id=read<uint32_t>(in);
            require(id>256 && id<parts.size() && !a.windows.count(id));
            auto& w=a.windows[id];
            unsigned size=read<uint8_t>(in);
            w.next=read<uint8_t>(in);
            require(size && size<=capacity && size<=a.complete && w.next<capacity &&
                    (size==capacity || !w.next));
            w.data.resize(size);
            for(auto& b:w.data) for(auto& v:b) v=read<uint8_t>(in);
        }
        return a;
    }
};
} // namespace world
