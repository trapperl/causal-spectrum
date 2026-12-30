#pragma once
#include "encoder.h"
#include "predictor.h"
#include "readout.h"
#include "../grow/checkpoint.h"
#include <memory>
#include <string>

namespace world::jepa {
using Bytes=std::vector<uint8_t>;
using Prob=std::array<uint32_t,32>;
constexpr unsigned T=0,I=1,S=2;
constexpr unsigned phases[]={1,3,2};
constexpr unsigned step=8; // one second on the continuous tape
inline constexpr grow::checkpoint_detail::Header format{'C','S','J','E','P','A','1',0,1,0,0,0};
inline void require(bool ok) {
    if(!ok) throw std::runtime_error("invalid predictive model or observation");
}
struct Packet {
    Bytes image=Bytes(3072), sound=Bytes(2000);
    void readFrom(std::istream& in) {
        in.read(reinterpret_cast<char*>(image.data()),image.size());
        in.read(reinterpret_cast<char*>(sound.data()),sound.size());
        require(bool(in));
    }
};
struct Observation {
    Bytes caption;
    uint32_t frames=0;
    bool next(std::istream& in) {
        char c;
        if(!in.get(c)) {require(in.eof()&&!in.bad());return false;}
        require(c=='B');
        auto n=read<uint32_t>(in);
        require(n<=512);
        caption.resize(n);
        if(n) in.read(reinterpret_cast<char*>(caption.data()),n);
        frames=read<uint32_t>(in);
        require(frames>0 && frames<=647511);
        return true;
    }
    void end(std::istream& in) const {require(read<uint8_t>(in)=='E');}
};
struct Scene {
    Code image=0,sound=0;
};
inline Inputs visible(Scene earlier,Scene current,Code caption,unsigned target) {
    return {current.image,current.sound,earlier.image,earlier.sound,target==T?0u:caption};
}
struct Joint {
    Encoder shared;
    std::array<Predictor,3> predictor;
    Readout decoder;
    uint32_t records=0,contexts=0;
    uint64_t frames=0;
    Scene scene(const Packet& p) const {
        return {shared.encode(I,p.image),shared.encode(S,p.sound)};
    }
    Code text(const Bytes& b) const {return b.empty()?0:shared.encode(T,b);}
    void fit(std::istream& in) {
        Observation item;
        Packet p;
        while(item.next(in)) {
            require(contexts<512);
            if(!item.caption.empty()) shared.add(T,item.caption,contexts);
            for(unsigned j=0;j<item.frames;++j) {
                p.readFrom(in);
                shared.add(I,p.image,contexts);shared.add(S,p.sound,contexts);
            }
            item.end(in);++contexts;
        }
        require(contexts>=2);
        shared.fit();
    }
    void train(std::istream& in) {
        Observation item;
        Packet p;
        auto start=records;
        while(item.next(in)) {
            require(records<UINT32_MAX && frames<=UINT64_MAX-item.frames);
            Code caption=text(item.caption);
            std::array<Scene,step*2+1> past{};
            if(!item.caption.empty()) decoder.add(T,caption,item.caption);
            for(unsigned j=0;j<item.frames;++j) {
                p.readFrom(in);
                auto at=[&](unsigned a)->Scene&{return past[a%past.size()];};
                at(j)=scene(p);
                if(j>=step && j%step==0 && !item.caption.empty())
                    predictor[T].observe(visible(at(j-step),at(j),0,T),caption,records);
                if(j<2*step) continue;
                // The target packet is encoded separately. Its code and bytes
                // are absent from the predictor's input, including at fit time.
                auto x=visible(at(j-2*step),at(j-step),caption,I);
                predictor[I].observe(x,at(j).image,records);
                predictor[S].observe(x,at(j).sound,records);
                // One-way readout: the representation and prediction machinery
                // never reads the decoder or receives a byte-level error.
                decoder.add(I,at(j).image,p.image);
                decoder.add(S,at(j).sound,p.sound);
            }
            item.end(in);frames+=item.frames;++records;
        }
        require(start<records);
    }
    void save(const std::string& path) const {
        grow::saveFile(path,[&](std::ostream& out){
            write(out,records);write(out,contexts);write(out,frames);
            shared.save(out);
            for(auto& p:predictor) p.save(out);
            decoder.save(out);
        },format);
    }
    void load(const std::string& path) {
        grow::loadFile(path,[&](std::istream& in){
            records=read<uint32_t>(in);contexts=read<uint32_t>(in);frames=read<uint64_t>(in);
            require(contexts>=2&&contexts<=512&&frames>=records);
            shared.load(in);
            for(auto& p:predictor) p.load(in);
            decoder.load(in);
        },format);
    }
    void info(std::ostream& out) const {
        out<<"CSJEPA1 records "<<records<<" frames "<<frames<<" contexts "<<contexts<<"\n";
        shared.info(out);
        for(unsigned k=0;k<3;++k) {out<<"predictor "<<"TIS"[k]<<" ";predictor[k].info(out);}
    }
    Prob forecast(unsigned k,std::istream& in) const {
        require(k<=S);
        Observation item;
        require(item.next(in) && item.frames>step);
        auto caption=k==T?0:text(item.caption);
        Packet p;Scene a,b;
        for(unsigned j=0;j<item.frames;++j) {
            p.readFrom(in);
            if(j==item.frames-step-1) a=scene(p);
            if(j==item.frames-1) b=scene(p);
        }
        item.end(in);require(!item.next(in));
        return predictor[k].predict(visible(a,b,caption,k));
    }
};
} // namespace world::jepa
