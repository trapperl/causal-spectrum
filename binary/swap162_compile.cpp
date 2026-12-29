// Compile *only* the submitted supports, classes and observed cells.
// There is no knowledge of block size, graph, role count or view here.
#include "swap162.h"
#include <algorithm>
#include <stdexcept>

namespace s162 {
Bytes compile_decoder(int d, const Result& r) {
    Bytes b;
    auto byte = [&](int x) {
        if (x < 0 || x > 255) throw std::runtime_error("decoder byte");
        b.push_back(x);
    };
    auto word = [&](int x) { byte(x & 255); byte(x >> 8); };
    std::vector<int> owner(d,-1);
    bool product = !r.parts.empty();
    for (int i=0; i<int(r.parts.size()); ++i)
        for (int p : r.parts[i].pins) {
            if (owner.at(p) != -1) product = false;
            owner[p] = i;
        }
    if (std::count(owner.begin(),owner.end(),-1)) product = false;
    for (auto& s : r.scopes) {
        if (s.pins.size()!=8) return {}; // no fully supported predictor
        // A cylinder that cuts a part cannot use this simple product table.
        if (product) for (int p : s.pins) {
            auto& q = r.parts[owner.at(p)].pins;
            if (!std::includes(s.pins.begin(),s.pins.end(),q.begin(),q.end()))
                product=false;
        }
    }
    word(d); word(r.scopes.size()); word(product ? r.parts.size() : 0);
    if (!product) {
        for (auto& s : r.scopes) {
            for (int p : s.pins) word(p);
            b.insert(b.end(),s.table.begin(),s.table.end());
        }
        return b;
    }

    std::vector<std::vector<int>> roles;
    std::vector<int> radix;
    for (auto& part : r.parts) {
        byte(part.pins.size());
        for (int p : part.pins) word(p);
        int n = part.cls.size();
        std::vector<std::vector<int>> groups;
        std::vector<int> id(n,-1);
        for (int x=0; x<n; ++x) {
            int root = part.cls[x];
            if (root==x) { id[x]=groups.size(); groups.emplace_back(); }
            id[x] = id.at(root);
            groups.at(id[x]).push_back(x);
        }
        word(groups.size());
        for (int c : id) byte(c);
        for (auto& g : groups) {
            word(g.size());
            for (int x : g) byte(x);
        }
        std::vector<int> unknown;
        for (int x=0; x<n; ++x) for (int y=x+1; y<n; ++y)
            if (part.relation.at(x*n+y)==2) unknown.push_back(x*256+y);
        word(unknown.size());
        for (int k : unknown) word(k);
        roles.push_back(id);
        radix.push_back(groups.size());
    }
    for (auto& s : r.scopes) {
        Mask route;
        for (int p : s.pins) route.push_back(owner[p]);
        std::sort(route.begin(),route.end());
        route.erase(std::unique(route.begin(),route.end()),route.end());
        byte(route.size());
        int width=1;
        for (int i : route) { word(i); width*=radix[i]; }
        Bytes table(4*width,255);
        for (int x=0; x<256; ++x) {
            int index=0;
            for (int i : route) {
                int raw=0, bit=1;
                for (int p : r.parts[i].pins) {
                    int k=std::lower_bound(s.pins.begin(),s.pins.end(),p)-s.pins.begin();
                    if ((x>>k)&1) raw |= bit;
                    bit*=2;
                }
                index=index*radix[i]+roles[i][raw];
            }
            for (int t=0; t<4; ++t) {
                int y=s.table[t*256+x];
                auto& v=table[t*width+index];
                if (y==255) continue;
                if (v!=255 && v!=y) throw std::runtime_error("unsafe quotient collision");
                v=y;
            }
        }
        b.insert(b.end(),table.begin(),table.end());
    }
    return b;
}
}
