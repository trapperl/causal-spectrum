#pragma once
#include "state.h"

namespace world {
// Factor-closed dictionary. Each nonliteral has a unique expansion and a
// reusable suffix obtained by dropping its first byte. No source types,
// record delimiters or maximum context length are supplied.
class Parts {
    struct Node {
        uint32_t head=0, suffix=0, depth=0, jump=0;
        uint8_t last=0;
        Row row;
    };
    std::vector<Node> nodes;
    std::map<uint64_t,uint32_t> edges;
    static uint64_t key(uint32_t p,uint8_t b) { return (uint64_t(p)<<8)|b; }
    uint32_t find(uint32_t p,uint8_t b) const {
        if(!p) return uint32_t(b)+1;
        auto it=edges.find(key(p,b));
        return it==edges.end()?0:it->second;
    }
    uint32_t atDepth(uint32_t p,uint32_t d) const {
        while(nodes[p].depth>d) {
            auto j=nodes[p].jump;
            p=nodes[j].depth>=d?j:nodes[p].suffix;
        }
        return p;
    }
    // Return to the first suffix whose outgoing edge exists. In training
    // also identify the shortest missing extension, whose children exist.
    uint32_t extend(uint32_t p,uint8_t b,uint32_t& missing) const {
        for(;;) {
            if(auto id=find(p,b)) return id;
            missing=p;
            p=nodes[p].suffix;
        }
    }
    void insert(uint32_t head,uint8_t b,uint32_t suffix) {
        if(nodes.size()>=UINT32_MAX) throw std::length_error("phrase dictionary full");
        uint32_t id=uint32_t(nodes.size()), d=nodes[head].depth+1;
        if(!edges.emplace(key(head,b),id).second) throw std::logic_error("duplicate phrase");
        uint32_t skip=atDepth(suffix,d&(d-1));
        nodes.push_back({head,suffix,d,skip,b,{}});
    }
public:
    Parts(): nodes(257) {
        for(int j=1;j<=256;++j) { nodes[j].last=uint8_t(j-1); nodes[j].depth=1; }
    }
    size_t size() const { return nodes.size(); }
    uint32_t depth(uint32_t p) const { return nodes.at(p).depth; }
    uint32_t atMost(uint32_t p,uint32_t depthLimit) const { return atDepth(p,depthLimit); }
    const Row& row(uint32_t p) const { return nodes.at(p).row; }
    Bytes expansion(uint32_t p) const {
        Bytes b;
        while(p) { b.push_back(nodes.at(p).last); p=nodes[p].head; }
        std::reverse(b.begin(),b.end());
        return b;
    }
    uint32_t follow(uint32_t p,uint8_t b) const {
        uint32_t unused=0;
        return extend(p,b,unused);
    }
    // Each update touches the full match and a logarithmic ladder of
    // proper suffixes, retaining the byte and the shortest missing prefix.
    uint32_t learn(uint32_t p,uint8_t b) {
        uint32_t missing=0, next=extend(p,b,missing);
        bool grow=false, touched=false;
        nodes[0].row.add(b);
        while(p) {
            auto hits=nodes[p].row.add(b);
            if(p==missing) { touched=true; grow=hits>=2; }
            p=nodes[p].depth<=4?nodes[p].suffix:atDepth(p,nodes[p].depth/2);
        }
        if(missing && !touched) grow=nodes[missing].row.add(b)>=2;
        if(grow) {
            insert(missing,b,next);
            next=uint32_t(nodes.size()-1);
        }
        return next;
    }
    // Lookup uses actual parts completed at the current position. A shallow
    // well-supported match may outrank a brand-new deeper match.
    uint32_t best(uint32_t p) const {
        while(p && !nodes[p].row.n) p=nodes[p].suffix;
        return p;
    }
    uint32_t shorter(uint32_t p) const { return nodes[p].suffix; }
    uint32_t within(uint32_t p,uint32_t cap) const {
        while(p>cap) {
            uint32_t j=nodes[p].jump;
            p=j>cap?j:nodes[p].suffix;
        }
        return p;
    }
    void save(std::ostream& out) const {
        count(out,nodes.size());
        for(size_t i=0;i<nodes.size();++i) {
            auto& n=nodes[i];
            if(i>256) { write(out,n.head); write(out,n.last); }
            n.row.save(out);
        }
    }
    static Parts load(std::istream& in) {
        Parts p;
        auto n=sizeOf(in,UINT32_MAX);
        if(n<257) throw std::runtime_error("missing literals");
        for(size_t i=0;i<n;++i) {
            if(i>256) {
                auto a=read<uint32_t>(in); auto b=read<uint8_t>(in);
                if(!a || a>=i) throw std::runtime_error("invalid phrase link");
                auto s=p.find(p.nodes[a].suffix,b);
                if(!s) throw std::runtime_error("missing suffix");
                p.insert(a,b,s);
            }
            p.nodes[i].row=Row::load(in);
        }
        return p;
    }
};
} // namespace world
