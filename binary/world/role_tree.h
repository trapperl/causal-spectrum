#pragma once
#include "state.h"
#include <numeric>
#include <sstream>

namespace world {

// A predictive partition of spellings. A shared leaf is a statistical
// decision, never permission to substitute histories in the exact model.
class RoleTree {
public:
    static constexpr unsigned sample=16384;
    struct Example { Bytes x; uint16_t y; };

private:
    static constexpr unsigned alphabet=257, depthLimit=8;
    inline static constexpr const char* names[]={
        "first","second","third","fourth","last","penultimate","from_end_3","from_end_4",
        "middle","quarter","three_quarters","span","minimum","maximum","range",
        "ends_equal","last_minus_first","second_minus_first","last_minus_penultimate",
        "ends_xor","end_nibbles","first_pair_nibbles","last_pair_nibbles","end_sum",
        "middle_minus_first","last_minus_middle","equal_neighbors","changes"
    };
    static constexpr unsigned features=sizeof(names)/sizeof(names[0]);
    using Cues=std::array<uint16_t,features>;
    using Mask=std::array<uint8_t,(alphabet+7)/8>;
    static unsigned cue(const Bytes& x,unsigned f) {
        unsigned n=unsigned(x.size());
        if(n<2 || n>216) return 256;
        if(f<4) return f<n?x[f]:256;
        if(f<8) return f-4<n?x[n-1-(f-4)]:256;
        unsigned a=x.front(),b=x.back(),m=x[n/2];
        switch(f) {
        case 8: return m;
        case 9: return x[n/4];
        case 10: return x[3*n/4];
        case 11: return n;
        case 12: return *std::min_element(x.begin(),x.end());
        case 13: return *std::max_element(x.begin(),x.end());
        case 14: return cue(x,13)-cue(x,12);
        case 15: return a==b;
        case 16: return (b-a)&255;
        case 17: return (x[1]-a)&255;
        case 18: return (b-x[n-2])&255;
        case 19: return a^b;
        case 20: return (a&240)|(b>>4);
        case 21: return (a&240)|(x[1]>>4);
        case 22: return (x[n-2]&240)|(b>>4);
        case 23: return (a+b)&255;
        case 24: return (m-a)&255;
        case 25: return (b-m)&255;
        default:
            unsigned equal=0;
            for(unsigned i=1;i<n;++i) equal+=x[i]==x[i-1];
            return f==26?equal:n-1-equal;
        }
    }

    struct Node {
        unsigned feature=features, question=0, no=0, yes=0, id=0;
        Mask mask{};
        bool accepts(unsigned v) const { return mask[v/8]&(1u<<(v%8)); }
    };
    std::vector<Node> nodes;
    unsigned count=0;

    // Let H/N be the parent rate, h/t the selected child's rate.
    // The drop in TOTAL binary squared error is
    // (h*N-H*t)^2 / (N*t*(N-t)). Round only after the subtraction.
    static uint64_t gain(unsigned n,unsigned hits,unsigned t,unsigned h) {
        uint64_t delta=uint64_t(h)*n-uint64_t(hits)*t;
        return uint64_t((__uint128_t(delta)*delta*UNIT)/(uint64_t(n)*t*(n-t)));
    }
    using Ids=std::vector<unsigned>;
    static Node choose(const std::vector<Example>& data,const std::vector<Cues>& x,
                       const Ids& ids) {
        Node best;
        uint64_t score=UNIT;
        const unsigned n=unsigned(ids.size());
        // Ascending keys fix ties by question within each feature. The
        // inverted lists visit only values that have at least one hit.
        std::map<unsigned,Ids> questions;
        for(auto i:ids) {
            unsigned y=data[i].y;
            questions[y>>8].push_back(i);
            questions[256+(y&255)].push_back(i);
            questions[512+y].push_back(i);
        }
        for(auto it=questions.begin();it!=questions.end();) {
            if(it->second.size()<8 || n-it->second.size()<8) it=questions.erase(it);
            else ++it;
        }
        for(unsigned f=0;f<features;++f) {
            std::array<unsigned,alphabet> support{}, freq{}, touched{};
            for(auto i:ids) ++support[x[i][f]];
            for(const auto& [q,list]:questions) {
                unsigned used=0;
                for(auto i:list) {
                    auto v=x[i][f];
                    if(!freq[v]++) touched[used++]=v;
                }
                unsigned t=0,h=0,H=unsigned(list.size());
                Mask mask{};
                for(unsigned j=0;j<used;++j) {
                    unsigned v=touched[j],c=freq[v];
                    freq[v]=0;
                    if(support[v]<4 || c*n<=support[v]*H) continue;
                    mask[v/8]|=uint8_t(1u<<(v%8));
                    t+=support[v]; h+=c;
                }
                if(t<32 || n-t<32) continue;
                auto g=gain(n,H,t,h);
                if(g>score) {
                    score=g; best.feature=f; best.question=q; best.mask=mask;
                }
            }
        }
        return best;
    }
    unsigned build(const std::vector<Example>& data,const std::vector<Cues>& x,
                   const Ids& ids,unsigned depth) {
        const unsigned k=unsigned(nodes.size());
        nodes.emplace_back();
        Node node;
        if(depth<depthLimit && ids.size()>=64) node=choose(data,x,ids);
        if(node.feature==features) node.id=count++;
        else {
            Ids no,yes;
            for(auto i:ids) (node.accepts(x[i][node.feature])?yes:no).push_back(i);
            node.no=build(data,x,no,depth+1);
            node.yes=build(data,x,yes,depth+1);
        }
        nodes[k]=node;
        return k;
    }
    unsigned readNode(std::istream& in,unsigned depth) {
        unsigned k=unsigned(nodes.size());
        nodes.emplace_back();
        Node node;
        node.feature=read<uint8_t>(in);
        if(node.feature==features) node.id=count++;
        else {
            node.question=read<uint32_t>(in);
            if(node.feature>=features || depth>=depthLimit || node.question>=512+65536)
                throw std::runtime_error("invalid predictive tree branch");
            for(auto& b:node.mask) b=read<uint8_t>(in);
            if(node.mask.back()>1 || node.mask==Mask{})
                throw std::runtime_error("invalid predictive tree mask");
            node.no=readNode(in,depth+1);
            node.yes=readNode(in,depth+1);
        }
        nodes[k]=node;
        return k;
    }

public:
    void fit(const std::vector<Example>& data) {
        if(data.size()>sample) throw std::length_error("too many role examples");
        std::vector<Cues> x(data.size());
        for(unsigned i=0;i<data.size();++i) {
            if(data[i].x.size()<2 || data[i].x.size()>216)
                throw std::invalid_argument("invalid role example span");
            for(unsigned f=0;f<features;++f) x[i][f]=uint16_t(cue(data[i].x,f));
        }
        nodes.clear(); count=0;
        if(data.empty()) return;
        Ids ids(data.size());
        std::iota(ids.begin(),ids.end(),0u);
        build(data,x,ids,0);
    }
    unsigned leaves() const { return count; }
    unsigned leaf(const Bytes& x) const {
        if(!count) return 0;
        unsigned k=0;
        while(nodes[k].feature!=features) {
            const auto& node=nodes[k];
            k=node.accepts(cue(x,node.feature))?node.yes:node.no;
        }
        return nodes[k].id;
    }
    unsigned randomLeaf(const Bytes& x) const {
        if(!count) return 0;
        uint64_t h=14695981039346656037ull;
        for(auto b:x) h=(h^b)*1099511628211ull;
        h=(h^(h>>30))*0xbf58476d1ce4e5b9ull;
        h=(h^(h>>27))*0x94d049bb133111ebull;
        return unsigned((h^(h>>31))%count);
    }
    std::string path(const Bytes& x) const {
        if(!count) return "unfit";
        std::ostringstream out;
        unsigned k=0;
        while(nodes[k].feature!=features) {
            const auto& node=nodes[k];
            unsigned v=cue(x,node.feature),q=node.question;
            bool yes=node.accepts(v);
            out<<names[node.feature]<<"="<<v<<"["
               <<(q<256?"next=":q<512?"second=":"pair=")
               <<(q<256?q:q<512?q-256:q-512)<<","<<(yes?"yes":"no")<<"]/";
            k=yes?node.yes:node.no;
        }
        out<<"role="<<nodes[k].id+1;
        return out.str();
    }
    void save(std::ostream& out) const {
        write(out,uint8_t(count!=0));
        // Preorder encoding makes child indices and leaf IDs implicit.
        for(const auto& node:nodes) {
            write(out,uint8_t(node.feature));
            if(node.feature==features) continue;
            write(out,uint32_t(node.question));
            for(auto b:node.mask) write(out,b);
        }
    }
    static RoleTree load(std::istream& in) {
        RoleTree t;
        auto active=read<uint8_t>(in);
        if(active>1) throw std::runtime_error("invalid predictive tree flag");
        if(active) t.readNode(in,0);
        return t;
    }
};
} // namespace world
