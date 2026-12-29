#pragma once
#include "state.h"
#include <sstream>

namespace world {
// These are observable registers, never fields supplied by task code.
// 0..63 are recent bytes. 64+k retains the byte last seen after k, until
// k is used again. The latter can survive an arbitrarily long distraction.
struct View {
    std::array<uint16_t,320> value{};
    uint8_t y=0;
    View()=default;
    View(const State& s,uint8_t b):y(b) {
        for(unsigned i=0;i<64;++i) value[i]=s.lag(i);
        std::copy(s.after.begin(),s.after.end(),value.begin()+64);
    }
    uint16_t operator()(unsigned i) const { return value[i]; }
};

struct Variable {
    static constexpr uint16_t none=320;
    std::array<uint16_t,4> fields{};
    uint16_t origin=none;
    uint8_t arity=0;
    bool operator==(const Variable& b) const {
        return fields==b.fields && origin==b.origin && arity==b.arity;
    }
    template<class Get> uint64_t key(const Get& get) const {
        uint64_t k=0;
        for(unsigned j=0;j<arity;++j) k=(k<<9)|get(fields[j]);
        return k;
    }
    static uint16_t field(const State& s,unsigned i) {
        return i<64?s.lag(i):s.after[i-64];
    }
    uint64_t key(const State& s) const {
        return key([&](unsigned i){return field(s,i);});
    }
    unsigned offset(const State& s) const { return origin==none?0:field(s,origin); }
    static std::string name(unsigned f) {
        return f<64?"lag"+std::to_string(f+1):"after("+std::to_string(f-64)+")";
    }
    std::string describe() const {
        std::string s=origin==none?"byte":"byte-"+name(origin);
        for(unsigned j=0;j<arity;++j) s+=(j?",":" given ")+name(fields[j]);
        return s;
    }
};

// For each observed prompt byte, propose new readouts of the stream. The
// code score only proposes a rule. Its *subsequent* predictions set its vote.
class Discovery {
    static constexpr unsigned batch=128;
    std::vector<View> sample;
    uint64_t visits=0, deadline=batch;
    Rows rows;
    Variable chosen;
    bool active=false;

    static int64_t cost(unsigned n) {
        static const auto table=[] {
            std::array<int64_t,batch+1> t{};
            for(unsigned j=1;j<=batch;++j) t[j]=int64_t(j)*log2q(j);
            return t;
        }();
        return table[n];
    }

    // Empirical conditional code length plus a charge for the field list
    // and occupied rows. All products retained jointly, even on zero
    // single-field gain. No hard-coded parity, labels or character sets.
    int64_t score(const Variable& v) const {
        std::array<uint64_t,batch> a{};
        unsigned j=0;
        for(auto& r:sample) {
            unsigned d=v.origin==v.none?0:r(v.origin);
            if(d==absent) return INT64_MAX;
            a[j++]=(v.key(r)<<8)|uint8_t(r.y-d);
        }
        std::sort(a.begin(),a.end());
        // A register that uniquely identifies every example deserves no
        // credit for "predicting" a high-entropy target on those same rows.
        std::array<bool,256> used{};
        unsigned kinds=0;
        for(auto code:a) if(!used[code&255]) { used[code&255]=true; ++kinds; }
        int rowPrice=3;
        while((1u<<(rowPrice-1))<kinds) ++rowPrice;
        int64_t bits=int64_t(9*(v.arity+(v.origin!=v.none)))<<16;
        for(unsigned i=0;i<batch;) {
            unsigned start=i;
            while(i<batch && (a[i]>>8)==(a[start]>>8)) {
                unsigned k=i++;
                while(i<batch && a[i]==a[k]) ++i;
                bits-=cost(i-k);
            }
            bits+=cost(i-start)+(rowPrice<<16);
        }
        return bits;
    }
    void discover() {
        Variable best;
        int64_t low=score(best);
        if(active) {
            int64_t old=score(chosen);
            if(old<low) { best=chosen; low=old; }
        }
        auto propose=[&](const Variable& v) {
            auto l=score(v);
            if(l<low) { low=l; best=v; }
        };
        std::vector<uint16_t> varying;
        for(uint16_t f=1;f<320;++f) {
            bool varies=false;
            for(auto& x:sample) if(x(f)!=sample.front()(f)) { varies=true; break; }
            if(!varies) continue;
            varying.push_back(f);
            propose({{f},Variable::none,1});
        }
        // Relative outcomes can share one law over disjoint byte ranges.
        for(uint16_t base=0;base<16;++base) propose({{},base,0});
        // Direct layouts at several scales and offsets. No singleton gate.
        for(unsigned skip:{1u,2u,4u,8u,16u}) {
            for(unsigned start=1;start<=8;++start) {
                Variable v;
                for(unsigned j=0;j<4 && start+j*skip<64;++j) {
                    v.fields[v.arity++]=uint16_t(start+j*skip);
                    if(v.arity>=2) propose(v);
                }
            }
        }
        // Counterexamples identify candidate products: collect registers
        // that actually differ, including long-lived registers. Preserve
        // univariate failures in this pool. Try sparse ordered tuples.
        if(varying.size()>=2) {
            for(unsigned t=0;t<32;++t) {
                const auto& a=sample[t], &b=sample[t+batch/2];
                if(a.y==b.y) continue;
                Variable v;
                for(unsigned k=0;k<varying.size() && v.arity<4;++k) {
                    auto f=varying[(t*17+k)%varying.size()];
                    if(a(f)==b(f)) continue;
                    v.fields[v.arity++]=f;
                    if(v.arity>=2) propose(v);
                }
            }
        }
        if(best.arity && best.arity<4) {
            auto v=best;
            ++v.arity;
            for(auto f:varying) {
                auto end=v.fields.begin()+v.arity-1;
                if(std::find(v.fields.begin(),end,f)==end) {
                    *end=f; propose(v);
                }
            }
        }
        // A new field definition gives a new count table. Never read old
        // counts through a different partition.
        if(!(chosen==best)) {
            rows.clear(); chosen=best;
            active=chosen.arity || chosen.origin!=Variable::none;
            if(active) for(auto& r:sample) {
                auto d=chosen.origin==chosen.none?0:r(chosen.origin);
                rows[chosen.key(r)].add(uint8_t(r.y-d));
            }
        }
    }
public:
    bool enabled() const { return active; }
    const Variable& variable() const { return chosen; }
    const Row* lookup(const State& s) const {
        if(!active || chosen.offset(s)==absent) return nullptr;
        auto it=rows.find(chosen.key(s));
        return it==rows.end()?nullptr:&it->second;
    }
    void observe(const State& s,uint8_t y) {
        if(active && chosen.offset(s)!=absent)
            rows[chosen.key(s)].add(uint8_t(y-chosen.offset(s)));
        ++visits;
        if(visits>deadline-batch) sample.emplace_back(s,y);
        if(visits==deadline) {
            discover();
            sample.clear();
            deadline+=std::min<uint64_t>(4096,deadline);
        }
    }
    void save(std::ostream& out) const {
        write(out,visits); write(out,deadline);
        write(out,chosen.arity); write(out,chosen.origin);
        for(auto f:chosen.fields) write(out,f);
        saveRows(out,rows);
        count(out,sample.size());
        for(auto& v:sample) {
            for(auto a:v.value) write(out,a);
            write(out,v.y);
        }
    }
    static Discovery load(std::istream& in) {
        Discovery x;
        x.visits=read<uint64_t>(in); x.deadline=read<uint64_t>(in);
        auto& v=x.chosen;
        v.arity=read<uint8_t>(in); v.origin=read<uint16_t>(in);
        if(v.arity>4 || v.origin>v.none || x.deadline<batch || x.deadline<=x.visits)
            throw std::runtime_error("bad variable");
        x.active=v.arity || v.origin!=v.none;
        for(auto& f:v.fields) {
            f=read<uint16_t>(in);
            if(f>=v.none) throw std::runtime_error("bad field");
        }
        x.rows=loadRows(in);
        auto n=sizeOf(in,batch-1);
        if(n!=batch-std::min<uint64_t>(batch,x.deadline-x.visits))
            throw std::runtime_error("bad proposal batch");
        x.sample.resize(n);
        for(auto& r:x.sample) {
            for(auto& a:r.value) {
                a=read<uint16_t>(in);
                if(a>absent) throw std::runtime_error("bad register");
            }
            r.y=read<uint8_t>(in);
        }
        return x;
    }
};
} // namespace world
