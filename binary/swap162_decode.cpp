// Standalone reader and exhaustive referee tests of the actual deployment bytes.
#include "swap162.h"
#include <algorithm>
#include <random>
#include <set>
#include <stdexcept>

namespace s162 {
namespace {
using Scene = std::array<uint64_t,8>;
void require(bool ok) { if (!ok) throw std::runtime_error("decoder check"); }
int extract(const Scene& x, const Mask& pins) {
    int v=0;
    for (auto i=pins.rbegin(); i!=pins.rend(); ++i)
        v=2*v+((x[*i/64]>>(*i%64))&1);
    return v;
}
void put(Scene& x, const Mask& pins, int v) {
    for (int p : pins) {
        auto mask=uint64_t(1)<<(p%64);
        x[p/64]=(x[p/64]&~mask) | ((v&1) ? mask : 0);
        v>>=1;
    }
}
struct Dictionary {
    Mask pins;
    Bytes role;
    std::vector<Bytes> lists;
    std::set<int> unknown;
    int residual(int v) const {
        auto& g=lists.at(role.at(v));
        auto pos=std::find(g.begin(),g.end(),v);
        require(pos!=g.end());
        return pos-g.begin();
    }
};
struct Edge { Mask route; Bytes table; };
struct Model {
    std::vector<Dictionary> dict;
    std::vector<Edge> edges;
    int predict(int j,int mode,const Scene& x) const {
        auto& e=edges.at(j);
        if (dict.empty()) return e.table.at(256*mode+extract(x,e.route));
        int k=mode;
        for (int i : e.route) {
            auto& h=dict.at(i);
            k=k*int(h.lists.size())+h.role.at(extract(x,h.pins));
        }
        return e.table.at(k);
    }
    Scene replace(const Scene& x) const {
        Scene z=x;
        for (auto& h : dict) {
            int v=extract(x,h.pins);
            auto& g=h.lists.at(h.role.at(v));
            require(g.size()==1 || g.size()==2);
            put(z,h.pins,g.at(g.size()-1-h.residual(v)));
        }
        return z;
    }
};
Model unpack(const Bytes& b,int d,int m,Metrics& out) {
    size_t pos=0;
    auto byte=[&]() -> int { return b.at(pos++); };
    auto word=[&]() { int x=byte(); return x+256*byte(); };
    auto data=[&](int n) {
        require(n>0 && pos+n<=b.size());
        Bytes v(b.begin()+pos,b.begin()+pos+n);
        pos+=n;
        return v;
    };
    require(word()==d && word()==m);
    Model model;
    int count=word();
    for (int i=0;i<count;i++) {
        Dictionary h;
        int w=byte();
        require(w>0 && w<=8);
        for (int k=0;k<w;k++) h.pins.push_back(word());
        int n=word();
        h.role=data(1<<w);
        for (int j=0;j<n;j++) h.lists.push_back(data(word()));
        int u=word();
        for (int j=0;j<u;j++) require(h.unknown.insert(word()).second);
        model.dict.push_back(h);
    }
    out["dictionary_bytes"]=pos-6;
    out["header_bytes"]=6;
    for (int j=0;j<m;j++) {
        Edge e;
        int w=count ? byte() : 8, len=4;
        for (int k=0;k<w;k++) {
            int a=word();
            e.route.push_back(a);
            len*=count ? int(model.dict.at(a).lists.size()) : 2;
        }
        e.table=data(len);
        out["symbol_bytes"]+=len;
        model.edges.push_back(e);
    }
    require(pos==b.size());
    out["model_bytes"]=pos;
    out["route_bytes"]=pos-6-out["dictionary_bytes"]-out["symbol_bytes"];
    return model;
}

// Count every equality for unequal classes. Force both directions of the B
// exception by materializing scenes at the sole separating exterior context.
void near_pairs(const Model& model,const Truth& truth,Metrics& out) {
    for (auto& h : model.dict) {
        int broken=0;
        for (int a=0;a<16;a++) for (int b=a+1;b<16;b++) {
            if (h.role[a]==h.role[b] || h.unknown.count(256*a+b)) continue;
            int diffs=0;
            for (int j=0;j<int(truth.scopes.size());j++) {
                auto& s=truth.scopes[j];
                if (!std::binary_search(s.begin(),s.end(),h.pins[0])) continue;
                Mask rest;
                std::set_difference(s.begin(),s.end(),h.pins.begin(),h.pins.end(),
                                    std::back_inserter(rest));
                require(rest.size()==4);
                int splits=0,last=0;
                for (int r=0;r<16;r++) {
                    Scene x{};
                    put(x,rest,r);
                    put(x,h.pins,a);
                    int u=extract(x,s);
                    put(x,h.pins,b);
                    int v=extract(x,s);
                    for (int t=0;t<4;t++) {
                        if (truth.tables[j][t*256+u]!=truth.tables[j][t*256+v]) {
                            ++splits;
                            last=16*t+r;
                        }
                    }
                }
                out["accidental_equalities"]+=64-splits;
                out["unequal_contexts"]+=64;
                diffs+=splits;
                if (splits==1) {
                    require(truth.view==1 && last/16==3);
                    Scene x{};
                    put(x,rest,last%16);
                    put(x,h.pins,a);
                    int y=model.predict(j,3,x);
                    put(x,h.pins,b);
                    int z=model.predict(j,3,x);
                    require(y<8 && z<8 && y!=z);
                    ++out["forced_B"];
                }
            }
            require(diffs>0);
            if (diffs==1) broken++;
        }
        require(broken==(truth.view==1));
    }
}
} // namespace

Metrics check_decoder(const Tape& tape,const Truth& truth,const Result& result,
                      const Bytes& bytes,uint64_t seed) {
    Metrics out;
    int d=tape.d,m=tape.m;
    auto model=unpack(bytes,d,m,out);
    require(model.dict.size()==result.parts.size());
    std::set<int> pins;
    for (int i=0;i<int(model.dict.size());i++) {
        auto& h=model.dict[i];
        auto& p=result.parts[i];
        require(h.pins==p.pins && h.pins.size()==4);
        for (int v : h.pins) require(pins.insert(v).second);
        int total=0;
        for (auto& list : h.lists) {
            require(std::is_sorted(list.begin(),list.end()));
            total+=list.size();
        }
        require(total==16);
        for (int a=0;a<16;a++) {
            auto& g=h.lists.at(h.role[a]);
            require(g.front()==p.cls.at(a) && g.at(h.residual(a))==a);
            ++out["spelling_checks"];
            for (int b=a+1;b<16;b++)
                require(h.unknown.count(256*a+b)==(p.relation.at(a*16+b)==2));
        }
        out["unresolved_in_decoder"]+=h.unknown.size();
    }
    require(truth.view==2 ? pins.empty() : int(pins.size())==d);
    require(out["unresolved_in_decoder"]==(truth.view==3 ? 2 : 0));
    // Compare the serialized routes first. Enumerating all 256 raw assignments
    // then covers every combination of representatives, including both endpoints.
    for (int j=0;j<m;j++) {
        auto& e=model.edges[j];
        Mask used;
        if (model.dict.empty()) used=e.route;
        else for (int i : e.route) {
            auto& h=model.dict.at(i);
            used.insert(used.end(),h.pins.begin(),h.pins.end());
        }
        std::sort(used.begin(),used.end());
        require(used==truth.scopes[j]);
        require(e.table.size()==(truth.view==0 ? 256u : truth.view==1 ? 324u :
                                 truth.view==2 ? 1024u : j==truth.missing_lamp ? 324u : 256u));
        for (int u=0;u<256;u++) {
            Scene x{};
            put(x,used,u);
            for (int t=0;t<4;t++) {
                int k=256*t+u, y=model.predict(j,t,x);
                if (j==truth.missing_lamp && k==truth.missing_index) {
                    require(y==255 && truth.alternate!=truth.tables[j][k]);
                    ++out["hole_refusals"];
                } else {
                    require(y==truth.tables[j][k]);
                    ++out["local_predictions"];
                }
            }
        }
    }
    if (truth.view!=3) near_pairs(model,truth,out);
    std::set<Scene> seen;
    for (auto& r : tape.rows) for (auto& x : r.pins) seen.insert(x);
    std::mt19937_64 gen(seed);
    for (int i=0;i<512;i++) {
        Scene x{};
        do {
            for (int k=0;k<d/64;k++) x[k]=gen();
        } while (!seen.insert(x).second);
        bool compose=truth.view<2;
        Scene z=compose ? model.replace(x) : x;
        if (compose) {
            require(model.replace(z)==x);
            for (auto& h : model.dict) {
                int a=extract(x,h.pins), b=extract(z,h.pins);
                require(h.role[a]==h.role[b] && ((a!=b)==(h.lists[h.role[a]].size()==2)));
                out["simultaneous_edits"]+=a!=b;
            }
            ++out["inverse_edits"];
        }
        for (int j=0;j<m;j++) {
            int a=extract(x,truth.scopes[j]), b=extract(z,truth.scopes[j]);
            for (int t=0;t<4;t++) {
                int k=256*t+a, y=model.predict(j,t,x);
                if (j==truth.missing_lamp && k==truth.missing_index) {
                    require(y==255);
                    ++out["fresh_unknown"];
                } else {
                    require(y==truth.tables[j][k]);
                    ++out["fresh_predictions"];
                }
                if (compose) {
                    require(y==model.predict(j,t,z) && y==truth.tables[j][256*t+b]);
                    ++out["edited_predictions"];
                }
            }
        }
    }
    out["fresh_scenes"]=512;
    out["role_bytes_per_scene"]=model.dict.size();
    out["residual_bytes_per_scene"]=model.dict.size();
    return out;
}
}
