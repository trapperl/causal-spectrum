#pragma once
#include "model.h"
#include "metric.h"
#include "../grow/model.h"

namespace world::jepa {
using Count=uint64_t;
inline Count featureLoss(const Prob& q,Code code) {
    Count total=0;
    for(unsigned i=0;i<dims;++i) {
        require(q[i] && q[i]<65536);
        total+=(16u<<16)-world::log2q((code>>i)&1?q[i]:65536-q[i]);
    }
    return total;
}
inline int credit(Count right,Count swapped) {
    return right==swapped?1:right<swapped?2:0;
}
struct Clip {
    // Fixed before fitting. No duration-dependent choice of prediction sites.
    std::array<Packet,42> packets;
    Bytes caption;
    bool readFrom(std::istream& in,const Observation& item) {
        caption=item.caption;
        Packet discard;
        for(unsigned i=0;i<item.frames;++i)
            (i<packets.size()?packets[i]:discard).readFrom(in);
        item.end(in);
        return item.frames>=packets.size();
    }
};
inline Bytes resize48(const Bytes& in) {
    require(in.size()==3072);
    Bytes out(48*48*3);
    for(unsigned y=0;y<48;++y) for(unsigned x=0;x<48;++x) {
        unsigned pos=(32*((2*y+1)/3)+(2*x+1)/3)*3;
        for(unsigned c=0;c<3;++c) out[(48*y+x)*3+c]=in[pos+c];
    }
    return out;
}
// Frozen CSWORLD8 scoring is separate from all fitting. For assignment, a
// deterministic 48x48 nearest-neighbour rendering restores its original stride.
struct Context {
    const Clip& clip;
    unsigned t;
    Inputs input(const Joint& m,unsigned k) const {
        return visible(m.scene(clip.packets[t-step]),m.scene(clip.packets[t]),
                       k==T?0:m.text(clip.caption),k);
    }
    const Bytes& target(unsigned kind) const {
        if(kind==T) return clip.caption;
        return kind==I?clip.packets[t+step].image:clip.packets[t+step].sound;
    }
};
inline Count reference(grow::Model& ref,const Context& ctx,unsigned k,
                       const Bytes& candidate,bool native) {
    ref.begin(false);
    auto prefix=[&](unsigned channel,const Bytes& payload) {
        for(auto byte:payload) ref.condition(channel,byte);
    };
    if(k!=T) prefix(1,ctx.clip.caption);
    for(unsigned t:{ctx.t-step,ctx.t}) {
        auto& p=ctx.clip.packets[t];
        if(native) prefix(2,resize48(p.image));else prefix(2,p.image);
        prefix(3,p.sound);
    }
    grow::Meter m;
    auto score=[&](const Bytes& payload) {
        for(auto byte:payload) ref.step(ref.prepare(k+1),byte,1,false,m);
    };
    if(native&&k==I) score(resize48(candidate));else score(candidate);
    ref.end(false);
    return m.bits;
}
struct Costs {
    Count n=0,bytes=0,supported=0,decoded=0,unconditional=0,reference32=0;
    std::array<Count,dims> ones{},model{},marginal{};
    void add(const Joint& m,unsigned kind,const Prob& q,Code observed,const Bytes& y) {
        auto base=m.predictor[kind].prior();
        ++n;bytes+=y.size();supported+=m.shared.supported(kind,y);
        for(unsigned i=0;i<dims;++i) {
            bool on=(observed>>i)&1;
            ones[i]+=on;
            model[i]+=(16u<<16)-world::log2q(on?q[i]:65536-q[i]);
            marginal[i]+=(16u<<16)-world::log2q(on?base[i]:65536-base[i]);
        }
        // Same readout, same bytes. Only the forecast supplied to it changes.
        for(unsigned p=0;p<phases[kind];++p) {
            auto a=m.decoder.law(kind,p,q),b=m.decoder.law(kind,p,base);
            for(size_t j=p;j<y.size();j+=phases[kind]) {
                decoded+=grow::loss(a[y[j]]);
                unconditional+=grow::loss(b[y[j]]);
            }
        }
    }
    void print(std::ostream& out,bool ref) const {
        unsigned varying=0;Count a=0,b=0,all=0,prior=0;
        for(unsigned j=0;j<dims;++j) {
            all+=model[j];prior+=marginal[j];
            if(!ones[j] || ones[j]==n) continue;
            ++varying;a+=model[j];b+=marginal[j];
        }
        out<<" targets "<<n<<" varying_bits "<<varying<<" excluded_bits "<<(dims-varying);
        if(n) out<<" all_feature_q16 "<<all/(dims*n)<<" all_marginal_q16 "<<prior/(dims*n);
        if(varying) out<<" feature_q16 "<<a/(varying*n)<<" marginal_q16 "<<b/(varying*n);
        out<<" bytes "<<bytes<<" supported_singles "<<supported;
        if(bytes) {
            out<<" readout_q16 "<<decoded/bytes<<" prior_readout_q16 "<<unconditional/bytes;
            if(ref) out<<" csworld8_32_q16 "<<reference32/bytes;
        }
        out<<"\n";
    }
};
struct Score {
    Paired paired;
    Costs costs;
    Count same=0,ties=0;
    struct Result { int net=0,carry=0,raw=0; };
    Result test(const Joint& m,grow::Model* ref,unsigned k,Context a,Context b) {
        // Both predictions are locked before either hidden target is read.
        auto v=a.input(m,k),w=b.input(m,k);
        auto pa=m.predictor[k].predict(v),pb=m.predictor[k].predict(w);
        auto& x=a.target(k);auto& y=b.target(k);
        auto u=m.shared.encode(k,x),z=m.shared.encode(k,y);
        same+=u==z;
        costs.add(m,k,pa,u,x);costs.add(m,k,pb,z,y);
        Result r;
        r.net=credit(featureLoss(pa,u)+featureLoss(pb,z),featureLoss(pa,z)+featureLoss(pb,u));
        ties+=r.net==1;
        if(k!=T) {
            Code ca=v[k-1],cb=w[k-1];
            auto distance=[](Code x,Code y){return __builtin_popcount(x^y);};
            r.carry=credit(distance(ca,u)+distance(cb,z),distance(ca,z)+distance(cb,u));
        }
        if(ref) {
            auto aa=reference(*ref,a,k,x,true),bb=reference(*ref,b,k,y,true);
            auto ab=reference(*ref,a,k,y,true),ba=reference(*ref,b,k,x,true);
            r.raw=credit(aa+bb,ab+ba);
            // Additional *same bytes* numbers: existing byte model sees
            // 32x32 here, unlike its training geometry and assignment arm.
            costs.reference32+=reference(*ref,a,k,x,false)+reference(*ref,b,k,y,false);
        }
        return r;
    }
    void group(Result a,Result b) {
        paired.add(a.net+b.net,a.carry+b.carry,a.raw+b.raw);
    }
};
inline void compare(const Joint& m,std::istream& in,grow::Model* ref,std::ostream& out) {
    std::array<Score,3> cross{},within{};
    std::array<Count,3> temporal{};
    uint32_t n=0,eligible=0,captions=0;
    Clip a,b;Observation item;
    while(item.next(in)) {
        bool first=a.readFrom(in,item);
        require(item.next(in));
        bool second=b.readFrom(in,item);
        require(n<=398);n+=2;
        if(!first || !second) continue; // exclude complete pair, no repair
        eligible+=2;
        for(unsigned k:{I,S}) {
            auto& w=within[k];auto& c=cross[k];
            // Distinct target positions. Each eligible recording contributes
            // twice to both sets. Pool inference uncertainty by recording pair.
            auto wa=w.test(m,ref,k,{a,8},{a,32});
            auto wb=w.test(m,ref,k,{b,8},{b,32});
            w.group(wa,wb);
            auto ca=c.test(m,ref,k,{a,9},{b,9});
            auto cb=c.test(m,ref,k,{a,33},{b,33});
            c.group(ca,cb);
            for(auto clip:{&a,&b}) {
                Code varied=0,base=0;
                for(unsigned t:{8u,9u,32u,33u}) {
                    Code code=m.shared.encode(k,Context{*clip,t}.target(k));
                    if(t==8) base=code;
                    varied|=base^code;
                }
                temporal[k]+=__builtin_popcount(varied);
            }
        }
        if(!a.caption.empty()&&!b.caption.empty()) {
            auto r=cross[T].test(m,ref,T,{a,9},{b,9});
            // One actual caption assignment, scored on the same 0..4 scale.
            cross[T].paired.add(2*r.net,0,2*r.raw);captions+=2;
        }
    }
    require(n && eligible);
    out<<"CSJEPA1 comparison records "<<n<<" eligible "<<eligible
       <<" short_pair_exclusions "<<n-eligible<<" caption_records "<<captions<<"\n";
    for(unsigned k=0;k<3;++k) {
        if(k!=T) out<<"temporal "<<"TIS"[k]<<" varying_ppm "
                     <<temporal[k]*1000000/(eligible*dims)<<"\n";
        for(unsigned mode=0;mode<(k==T?1u:2u);++mode) {
            auto& s=mode?within[k]:cross[k];
            out<<(mode?"within ":"cross ")<<"TIS"[k]<<" identical_targets "<<s.same
               <<" learned_ties "<<s.ties<<" ";
            s.paired.report(out,k!=T,ref!=nullptr);s.costs.print(out,ref!=nullptr);
        }
    }
}
} // namespace world::jepa
