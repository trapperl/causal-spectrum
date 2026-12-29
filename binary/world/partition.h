#pragma once
#include "state.h"
#include <random>
#include <numeric>

namespace world {
// Empirical conditional laws learned by recursive questions. Each node
// chooses a feature and cut by reduction of multiclass squared error.
class Partition {
public:
    static constexpr unsigned width=52, classes=5, scale=65536, trees=24;
    using X=std::array<uint8_t,width>;
    using Y=std::array<uint32_t,classes>;
    struct Example { X x; uint8_t y; };
private:
    struct Node {
        Y counts{};
        uint8_t field=0,cut=0;
        uint32_t right=0;
    };
    std::vector<Node> nodes;
    std::vector<uint32_t> roots;
    // <= 120,000 samples per tree, so even the scaled square fits uint64.
    static uint64_t value(const Y& hist,unsigned n) {
        uint64_t sum=0;
        for(uint64_t v:hist) sum+=v*v;
        return sum*scale/n;
    }
    struct Trainer {
        const std::vector<Example>& data;
        std::vector<Node>& nodes;
        unsigned fields;
        std::mt19937 rng{165};
        std::vector<unsigned> index;
        uint32_t grow(unsigned start,unsigned n,unsigned depth) {
            uint32_t here=nodes.size();
            nodes.emplace_back();
            Y all{};
            for(unsigned i=start;i<start+n;++i) ++all[data[index[i]].y];
            nodes[here].counts=all;
            if(n<12 || depth==16 || *std::max_element(all.begin(),all.end())==n) return here;
            uint64_t best=value(all,n);
            unsigned field=0,cut=0,left=0;
            X order{};
            std::iota(order.begin(),order.end(),0);
            for(unsigned j=0;j<std::min(fields,12u);++j) {
                std::swap(order[j],order[j+rng()%(fields-j)]);
                unsigned f=order[j];
                std::array<Y,256> bucket{};
                unsigned lo=255,hi=0;
                for(unsigned i=start;i<start+n;++i) {
                    auto& row=data[index[i]];
                    unsigned b=row.x[f];
                    ++bucket[b][row.y];
                    lo=std::min(lo,b); hi=std::max(hi,b);
                }
                Y a{},b=all;
                unsigned k=0;
                for(unsigned t=lo;t<hi;++t) {
                    unsigned old=k;
                    for(unsigned c=0;c<classes;++c) {
                        auto x=bucket[t][c];
                        a[c]+=x; b[c]-=x; k+=x;
                    }
                    if(k==old || k<5 || n-k<5) continue;
                    auto score=value(a,k)+value(b,n-k);
                    if(score>best) { best=score; field=f; cut=t; left=k; }
                }
            }
            if(!left) return here;
            unsigned i=start,j=start+n;
            while(i<j) {
                if(data[index[i]].x[field]<=cut) ++i;
                else std::swap(index[i],index[--j]);
            }
            nodes[here].field=field;
            nodes[here].cut=cut;
            grow(start,left,depth+1);
            auto other=grow(start+left,n-left,depth+1);
            nodes[here].right=other;
            return here;
        }
    };
    uint32_t verify(uint32_t i,unsigned depth,unsigned fields) const {
        if(i>=nodes.size() || depth>16) throw std::runtime_error("bad tree");
        auto& node=nodes[i];
        auto n=std::accumulate(node.counts.begin(),node.counts.end(),uint64_t{});
        if(!n || n>120000 || node.field>=fields) throw std::runtime_error("bad leaf");
        if(!node.right) return i+1;
        auto mid=verify(i+1,depth+1,fields);
        if(mid!=node.right) throw std::runtime_error("bad branch");
        auto end=verify(mid,depth+1,fields);
        for(unsigned j=0;j<classes;++j)
            if(node.counts[j]!=nodes[i+1].counts[j]+nodes[mid].counts[j])
                throw std::runtime_error("bad split");
        return end;
    }
public:
    bool empty() const {return nodes.empty();}
    size_t size() const {return nodes.size();}
    void fit(const std::vector<Example>& data,unsigned fields=width) {
        if(!fields || fields>width || data.empty() || data.size()>8000000)
            throw std::runtime_error("invalid training set");
        nodes.clear(); roots.clear();
        Trainer t{data,nodes,fields,std::mt19937{165},{}};
        t.index.resize(data.size());
        std::iota(t.index.begin(),t.index.end(),0u);
        unsigned n=std::min<unsigned>(120000,data.size()-data.size()/5);
        for(unsigned j=0;j<trees;++j) {
            for(unsigned i=0;i<n;++i)
                std::swap(t.index[i],t.index[i+t.rng()%(data.size()-i)]);
            roots.push_back(t.grow(0,n,0));
        }
    }
    Y predict(const X& x) const {
        Y ans{};
        for(auto i:roots) {
            while(nodes[i].right) {
                auto& p=nodes[i];
                i=x[p.field]<=p.cut?i+1:p.right;
            }
            const auto& h=nodes[i].counts;
            unsigned n=std::accumulate(h.begin(),h.end(),0u);
            for(unsigned j=0;j<classes;++j) ans[j]+=uint64_t(h[j])*scale/n;
        }
        for(auto& v:ans) v/=trees;
        return ans;
    }
    void save(std::ostream& out) const {
        count(out,nodes.size());
        for(auto& p:nodes) {
            for(auto n:p.counts) write(out,n);
            write(out,p.field); write(out,p.cut); write(out,p.right);
        }
    }
    static Partition load(std::istream& in,unsigned fields=width) {
        Partition t;
        auto n=sizeOf(in,trees*48001);
        while(n--) {
            Node p;
            for(auto& v:p.counts) v=read<uint32_t>(in);
            p.field=read<uint8_t>(in); p.cut=read<uint8_t>(in); p.right=read<uint32_t>(in);
            t.nodes.push_back(p);
        }
        if(t.empty()) return t;
        uint32_t i=0;
        for(unsigned j=0;j<trees;++j) {
            t.roots.push_back(i);
            i=t.verify(i,0,fields);
        }
        if(i!=t.size()) throw std::runtime_error("extra nodes");
        return t;
    }
};
} // namespace world
