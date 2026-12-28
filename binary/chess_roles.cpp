// 156. Contextual equivalence of future options. Use 154's rules and RNG only.
#define CHESS_REPAIR_TEST
#include "chess_repair.cpp"
#include <queue>
#include <climits>
namespace study156 {
using V=vector<int>;
void check(bool ok,const char *why) { if (!ok) throw runtime_error(why); }
template<class T> int sizeOf(const T& v) { return int(v.size()); }
void distinct(V& v) {
    sort(v.begin(),v.end());
    v.erase(unique(v.begin(),v.end()),v.end());
}
bool has(const V& v,int a) { return binary_search(v.begin(),v.end(),a); }
template<class... Args> void emit(const char *kind,const Args&... values) {
    cout<<kind;
    ((cout<<'\t'<<values),...);
    cout<<'\n';
}

// Low bit: White 0, Black 1. High bits encode observation.
enum { LIVE=0, CHECKED=2, MATE=4, DRAW=6 };
struct Edge { int move,to; };
struct Node { int status; vector<Edge> edges; };
using Graph=vector<Node>;
struct World { Graph g; V orbit; };
struct Board { int w,b,p,side; };
int code(Board a) { return ((a.w*64+a.b)*64+a.p)*2+a.side; }
int transform(int i,int t) {
    int x=i%8,y=i/8;
    if (t&1) swap(x,y);
    return ((t&2)?7-x:x)+8*((t&4)?7-y:y);
}
int canonical(Board a) {
    int best=code(a);
    for (int t=1;t<8;++t)
        best=min(best,code({transform(a.w,t),transform(a.b,t),transform(a.p,t),a.side}));
    return best;
}
Pos position(Board a,int slider) {
    Pos p{};
    p.turn=a.side?-1:1; p.ep=-1;
    p.k[0]=a.w; p.k[1]=a.b;
    p.b[a.w]=6; p.b[a.b]=-6; p.b[a.p]=slider;
    p.key=fullKey(p);
    return p;
}
World build(int slider) {
    World w;
    V index(64*64*64*2,-1);
    vector<Board> boards;
    for (int i=0;i<64;++i) for (int j=0;j<64;++j) {
        if (max(abs(i%8-j%8),abs(i/8-j/8))<=1) continue;
        for (int k=0;k<64;++k) if (k!=i && k!=j) for (int s:{0,1}) {
            Board a{i,j,k,s};
            if (!s && attacked(position(a,slider).b,j,1)) continue;
            index[code(a)]=sizeOf(boards);
            boards.push_back(a);
        }
    }
    // After Black captures the slider every bare-kings ending is a terminal draw.
    int bareId=sizeOf(boards);
    w.g.resize(boards.size()+1);
    for (int i=0;i<sizeOf(boards);++i) {
        Board a=boards[i];
        int rep=index[canonical(a)];
        check(rep>=0 && rep<=i,"symmetry closure");
        w.orbit.push_back(rep);
        Node& n=w.g[i];
        Pos p=position(a,slider);
        List moves;
        legal(p,moves);
        n.status=(inCheck(p)?(moves.n?CHECKED:MATE):(moves.n?LIVE:DRAW))+a.side;
        check(n.status!=MATE,"unexpected White mate");
        n.edges.reserve(moves.n);
        for (int h=0;h<moves.n;++h) {
            int m=moves.m[h],from=m%64,to=(m/64)%64;
            Pos q=play(p,m);
            int k=from==a.p?to:a.p;
            int j=to==a.p?bareId:index[code({q.k[0],q.k[1],k,1-a.side})];
            check(j>=0 && (j==bareId || q.b[k]==slider),"transition closure");
            n.edges.push_back({m,j});
        }
    }
    w.g[bareId].status=DRAW; w.orbit.push_back(bareId);
    return w;
}

// Refine by exact binary rows. Each column asks if some move reaches
// one previous role. Include the old name so distinctions survive.
V options(const Node& n,const V& r) {
    V row;
    row.reserve(n.edges.size());
    for (auto e:n.edges) row.push_back(r[e.to]);
    distinct(row);
    return row;
}
template<class K> int intern(map<K,int>& ids,const K& k) {
    return ids.emplace(k,sizeOf(ids)).first->second;
}
struct Witness { int depth,yes,no,move,question; };
Witness separate(const Graph& g,const V& old,int depth,int a,int b) {
    check(old[a]==old[b],"different parents");
    for (int pass=0;pass<2;++pass) {
        for (auto e:g[a].edges) {
            int target=old[e.to];
            if (none_of(g[b].edges.begin(),g[b].edges.end(),
                        [&](Edge x){return old[x.to]==target;}))
                return {depth,a,b,e.move,target};
        }
        swap(a,b);
    }
    throw logic_error("no distinguishing question");
}
V refine(const Graph& g,const V& old,int depth,vector<Witness>& proofs) {
    map<pair<int,V>,int> ids;
    V next,first(g.size(),-1);
    for (int i=0;i<sizeOf(g);++i) {
        int parent=old[i],before=sizeOf(ids);
        int r=intern(ids,make_pair(parent,options(g[i],old)));
        if (before==r) {
            if (first[parent]<0) first[parent]=i;
            else proofs.push_back(separate(g,old,depth,i,first[parent]));
        }
        next.push_back(r);
    }
    return next;
}
int classes(const V& r) { return 1+*max_element(r.begin(),r.end()); }
V initial(const Graph& g) {
    map<int,int> ids;
    V r;
    for (auto& n:g) r.push_back(intern(ids,n.status));
    return r;
}
V shuffleWithin(V values,const V& group,U seed) {
    map<int,V> blocks;
    for (int i=0;i<sizeOf(values);++i) blocks[group[i]].push_back(i);
    Rng rng(seed);
    for (auto& [key,idx]:blocks) for (int j=sizeOf(idx);j>1;--j)
        swap(values[idx[j-1]],values[idx[rng.below(j)]]);
    return values;
}

// Independent board reference. FIFO propagation visits wins in distance
// order. Black must have only losing options. Unresolved cycles are drawn.
V rawSolve(const Graph& g) {
    int n=sizeOf(g);
    vector<V> previous(n);
    V dist(n,-1),pending(n);
    queue<int> todo;
    for (int i=0;i<n;++i) {
        pending[i]=sizeOf(g[i].edges);
        for (auto e:g[i].edges) previous[e.to].push_back(i);
        if (g[i].status==MATE+1) { dist[i]=0; todo.push(i); }
    }
    while (!todo.empty()) {
        int x=todo.front(); todo.pop();
        for (int y:previous[x]) if (dist[y]<0) {
            if ((g[y].status&1) && --pending[y]>0) continue;
            dist[y]=dist[x]+1;
            todo.push(y);
        }
    }
    return dist;
}
struct Role { int status=-1; V children; };
using Model156=vector<Role>;
Model156 project(const Graph& g,const V& r) {
    Model156 model(classes(r));
    for (int i=0;i<sizeOf(g);++i) {
        Role& a=model[r[i]];
        if (a.status==-1) a={g[i].status,options(g[i],r)};
        check(a.status==g[i].status,"status changed");
    }
    return model;
}
// Independent synchronous mate-in-h rounds on the representative graph.
V solve(const Model156& m) {
    V d(m.size(),-1);
    for (int i=0;i<sizeOf(m);++i) if (m[i].status==MATE+1) d[i]=0;
    for (int h=1;;++h) {
        V wave;
        for (int i=0;i<sizeOf(m);++i) if (d[i]<0 && !m[i].children.empty()) {
            auto& row=m[i].children;
            auto won=[&](int c){return d[c]>=0;};
            bool win=(m[i].status&1)?all_of(row.begin(),row.end(),won)
                                   :any_of(row.begin(),row.end(),won);
            if (win) wave.push_back(i);
        }
        if (wave.empty()) return d;
        for (int x:wave) d[x]=h;
    }
}
V preferred(const Model156& model,const V& dist,int i) {
    V good;
    for (int c:model[i].children)
        if (dist[c]==(dist[i]<0?-1:dist[i]-1)) good.push_back(c);
    check(good.empty()==model[i].children.empty(),"no best option");
    return good;
}
V rawMoves(const Node& n,const V& d) {
    V best;
    int top=INT_MIN;
    for (auto e:n.edges) {
        int value=d[e.to]<0?0:INT_MAX-d[e.to];
        if (n.status&1) value=-value;
        if (value>top) { top=value; best.clear(); }
        if (value==top) best.push_back(e.move);
    }
    return best;
}
struct Errors {
    int options=0,outcome=0,distance=0,moves=0,missing=0,removed=0,added=0;
    V bad;
};
Errors compare(const Graph& g,const V& raw,const V& r,const Model156& model,
               const V& dist,const V& last) {
    Errors a;
    for (int i=0;i<sizeOf(g);++i) {
        int id=r[i];
        V available=options(g[i],r),wanted=preferred(model,dist,id),chosen;
        bool missing=any_of(wanted.begin(),wanted.end(),[&](int x){return !has(available,x);});
        for (auto e:g[i].edges) if (has(wanted,r[e.to])) chosen.push_back(e.move);
        bool wrong=missing || chosen!=rawMoves(g[i],raw);
        a.options+=available!=model[id].children;
        a.outcome+=(raw[i]<0)!=(dist[id]<0);
        a.distance+=raw[i]!=dist[id]; // Includes changed outcomes.
        a.moves+=wrong; a.missing+=missing;
        a.bad.push_back(wrong);
        if (!last.empty()) {
            a.added+=wrong && !last[i];
            a.removed+=!wrong && last[i];
        }
    }
    return a;
}

void symmetry(const World& w,const V& r,const Model156& model,const V& dist) {
    V count(model.size());
    int split=0,orbits=0;
    for (int i=0;i<sizeOf(w.g);++i) {
        if (w.orbit[i]==i) { ++count[r[i]]; ++orbits; }
        if (r[i]!=r[w.orbit[i]]) ++split;
    }
    int terminal=0,playable=0,choice=0,example=-1;
    for (int i=0;i<sizeOf(model);++i) if (count[i]>1) {
        if (model[i].children.empty()) ++terminal;
        else {
            ++playable;
            choice+=model[i].children.size()>1;
            if (example<0 || (model[example].children.size()==1 && model[i].children.size()>1))
                example=i;
        }
    }
    emit("symmetry",orbits,split,terminal,playable,choice);
    if (example>=0) {
        int lo=INT_MAX,hi=0;
        for (int i=0;i<sizeOf(w.g);++i) if (r[i]==example) {
            int m=sizeOf(w.g[i].edges);
            lo=min(lo,m); hi=max(hi,m);
        }
        // Structural explanation only. No board, identifier or weights.
        emit("example",count[example],model[example].status&1,lo,hi,
             model[example].children.size(),preferred(model,dist,example).size());
    }
}
void planning(const World& w) {
    const Graph& g=w.g;
    V raw=rawSolve(g),r=initial(g),last;
    long long edges=0;
    int live=0;
    for (auto& n:g) { edges+=n.edges.size(); live+=!n.edges.empty(); }
    // Explicit storage in 32-bit words. Offsets include the sentinel.
    long long actions=4*(g.size()+1+2*edges);
    emit("raw",g.size(),live,edges,actions,actions+8*g.size(),
         count(raw.begin(),raw.end(),-1),*max_element(raw.begin(),raw.end()));
    auto evaluate=[&](string label,const V& ids) {
        auto model=project(g,ids);
        V dist=solve(model);
        Errors a=compare(g,raw,ids,model,dist,last);
        long long n=0;
        for (auto& b:model) n+=b.children.size();
        long long bytes=actions+4*(g.size()+3*model.size()+1+n);
        emit("plan",label,model.size(),n,bytes,a.options,a.outcome,a.distance,
             a.moves,a.missing,a.removed,a.added);
        if (label=="stable") symmetry(w,ids,model,dist);
        last=move(a.bad);
    };
    vector<Witness> proofs;
    int depth=0;
    emit("refine",0,classes(r),0);
    while (true) {
        int before=sizeOf(proofs),k=classes(r);
        V next=refine(g,r,depth+1,proofs);
        int added=sizeOf(proofs)-before;
        check(classes(next)==k+added,"inconsistent split count");
        if (!added) { check(next==r,"not stable"); break; }
        r.swap(next); ++depth;
        emit("refine",depth,classes(r),added);
        if (depth==2 || depth==4 || depth==6 || depth==8)
            evaluate("R"+to_string(depth),r);
    }
    emit("proofs",proofs.size(),depth+1);
    evaluate("stable",r);
    last.clear();
    evaluate("scrambled",shuffleWithin(r,initial(g),15601));
}

// Structural keys. R1 is (status, set of successor statuses), encoded
// without collisions. R2 is (R1, sorted unique child R1 values). These
// names do not depend on a shared enumeration of either graph.
using Key=V;
struct Views {
    vector<Key> shapes;
    V index;
};
Views visible(const Graph& g) {
    V one;
    for (auto& n:g) {
        int bits=0;
        for (auto e:n.edges) bits|=1<<g[e.to].status;
        one.push_back((n.status<<8)|bits);
    }
    Views v;
    map<Key,int> names;
    for (int i=0;i<sizeOf(g);++i) {
        Key k{one[i]};
        V children=options(g[i],one);
        k.insert(k.end(),children.begin(),children.end());
        int id=intern(names,k);
        if (id==sizeOf(v.shapes)) v.shapes.push_back(k);
        v.index.push_back(id);
    }
    return v;
}
int turn(const Key& k) { return (k.front()>>8)&1; }
Key flat(const Key& k) {
    int leaves=0;
    for (int i=1;i<sizeOf(k);++i) leaves|=k[i]&255;
    return {k.front(),leaves};
}
struct Counts {
    int total=0;
    V yes;
    void add(int width,const V& targets) {
        if (!total) yes.resize(width);
        ++total;
        for (int q:targets) ++yes.at(q);
    }
    int predict(int q,bool majority) const {
        if (majority) return (2*yes[q]>total)-(2*yes[q]<total);
        return (yes[q]==total)-(yes[q]==0);
    }
};
enum Arm { R2, R1, FLAT, SHUFFLE, FLAT_VOTE, R2_VOTE, BLIND, ARMS };
const char* names[]={"R2","R1","flat","shuffle","flat_vote","R2_vote","blind"};
struct Forecast {
    array<V,ARMS> answer;
    array<bool,ARMS> missing{};
};
using Table156=map<Key,Counts>;
struct Learner {
    vector<Key> questions;
    map<Key,int> ids;
    Table156 two,one,merged,shuffled,blind;

    // No world, move count, identity, test vocabulary or eligibility mask.
    Forecast predict(const Key& k) const {
        Forecast f;
        auto fill=[&](Arm arm,const Table156& table,const Key& key,bool vote=false) {
            auto pos=table.find(key);
            f.missing[arm]=pos==table.end();
            for (int i=0;i<sizeOf(questions);++i)
                f.answer[arm].push_back(f.missing[arm]?0:pos->second.predict(i,vote));
        };
        fill(R2,two,k); fill(R1,one,{k.front()}); fill(FLAT,merged,flat(k));
        fill(SHUFFLE,shuffled,k); fill(FLAT_VOTE,merged,flat(k),true);
        fill(R2_VOTE,two,k,true); fill(BLIND,blind,{turn(k)},true);
        return f;
    }
};
Learner fit(const Graph& g) {
    const Views v=visible(g);
    Learner m;
    V roots,keys,parents;
    for (int i=0;i<sizeOf(g);++i) if (!g[i].edges.empty()) {
        roots.push_back(i); keys.push_back(v.index[i]);
        parents.push_back(v.shapes[v.index[i]].front());
        for (auto e:g[i].edges) m.ids.emplace(v.shapes[v.index[e.to]],-1);
    }
    for (auto& [key,id]:m.ids) {
        id=sizeOf(m.questions);
        m.questions.push_back(key);
    }
    V shuffled=shuffleWithin(keys,parents,15602);
    for (int i=0;i<sizeOf(roots);++i) {
        auto& k=v.shapes[keys[i]];
        auto& s=v.shapes[shuffled[i]];
        check(k.front()==s.front(),"shuffle escaped R1");
        V y;
        for (int child:options(g[roots[i]],v.index))
            y.push_back(m.ids.at(v.shapes[child]));
        int n=sizeOf(m.questions);
        m.two[k].add(n,y);
        m.one[{k.front()}].add(n,y);
        m.merged[flat(k)].add(n,y);
        m.shuffled[s].add(n,y);
        m.blind[{turn(k)}].add(n,y);
    }
    return m;
}
V mask(const Learner& m,const Key& k) {
    V result;
    for (int q=0;q<sizeOf(m.questions);++q) {
        int parent=m.questions[q].front();
        if (!(parent&15)) continue;  // no live grandchildren
        if (!binary_search(k.begin()+1,k.end(),parent)) continue;
        int n=0;
        for (auto& other:m.questions) n+=other.front()==parent;
        if (n>1) result.push_back(q);
    }
    return result;
}
struct Cell156 {
    // [truth][answer + 1], answers are -1,0,+1
    int n[2][3]{};
    int changed=0;
};
struct Audit {
    int roots=0,empty=0,newRoot=0,newTargets=0,targets=0;
    array<int,ARMS> missing{};
    vector<array<Cell156,ARMS>> data;
};
void transfer(const Learner& m,const World& w) {
    auto& g=w.g;
    const Views v=visible(g);
    // Freeze all predictions before looking up any test successor's R2.
    // Repeated structural inputs always receive the very same forecast.
    vector<Forecast> frozen;
    for (auto& k:v.shapes) frozen.push_back(m.predict(k));
    vector<V> masks;
    for (auto& k:v.shapes) masks.push_back(mask(m,k));
    Audit scores[2][2];
    for (auto& group:scores) for (auto& side:group) side.data.resize(m.questions.size());
    for (int i=0;i<sizeOf(g);++i) if (!g[i].edges.empty()) {
        int id=v.index[i],side=turn(v.shapes[id]);
        auto& f=frozen[id];
        auto& eligible=masks[id];
        V y=options(g[i],v.index);
        int novel=0;
        V known;
        for (int j:y) {
            auto it=m.ids.find(v.shapes[j]);
            if (it==m.ids.end()) ++novel;
            else known.push_back(it->second);
        }
        distinct(known);
        for (int group=0;group<2;++group) {
            if (!group && w.orbit[i]!=i) continue;
            Audit& a=scores[group][side];
            ++a.roots; a.empty+=eligible.empty();
            a.newRoot+=novel>0; a.newTargets+=novel; a.targets+=sizeOf(y);
            for (int arm=0;arm<ARMS;++arm) a.missing[arm]+=f.missing[arm];
            for (int q:eligible) {
                int truth=has(known,q);
                for (int arm=0;arm<ARMS;++arm) {
                    auto& c=a.data[q][arm];
                    ++c.n[truth][1+f.answer[arm][q]];
                    c.changed+=f.answer[arm][q]!=f.answer[R2][q];
                }
            }
        }
    }
    emit("fit",m.two.size(),m.one.size(),m.merged.size(),m.questions.size());
    for (int group=0;group<2;++group) for (int side=0;side<2;++side) {
        Audit& a=scores[group][side];
        string s=group?"boards":"orbits",t=side?"black":"white";
        emit("test",s,t,a.roots,a.empty,a.newRoot,a.newTargets,a.targets);
        for (int arm=0;arm<ARMS;++arm) {
            emit("missing",s,t,names[arm],a.missing[arm]);
            for (int q=0;q<sizeOf(m.questions);++q) {
                if (turn(m.questions[q])==side) continue;
                auto& c=a.data[q][arm];
                emit("question",s,t,q,names[arm],c.n[0][0],c.n[0][1],c.n[0][2],
                      c.n[1][0],c.n[1][1],c.n[1][2],c.changed);
            }
        }
    }
}

// Development fixtures. Both tests and smoke leave all queen positions sealed.
World fixture() {
    World w;
    w.g={{DRAW,{}},{MATE+1,{}},{DRAW+1,{}}};
    for (int i=0;i<48;++i) w.g.push_back({i%3,{}});
    V live[2];
    for (int i=3;i<sizeOf(w.g);++i) live[w.g[i].status&1].push_back(i);
    Rng rng(15603);
    for (int i=3;i<sizeOf(w.g);++i) {
        int other=1-(w.g[i].status&1);
        auto& v=live[other];
        int n=1+rng.below(5);
        for (int j=0;j<n;++j) {
            int child=v[rng.below(sizeOf(v))];
            if (!j && i%4!=0) child=other?(1+(i%2)):0;
            w.g[i].edges.push_back({j,child});
        }
    }
    w.orbit.resize(w.g.size()); iota(w.orbit.begin(),w.orbit.end(),0);
    return w;
}
void tests() {
    Graph g={{MATE+1,{}},{DRAW,{}},{LIVE,{{5,0},{6,0},{7,4}}},
             {LIVE+1,{{1,2},{2,1}}},{CHECKED+1,{{3,2}}},
             {LIVE,{{4,4}}},{LIVE+1,{{1,5},{2,2}}},
             {LIVE,{{8,8}}},{LIVE+1,{{9,7}}}};
    V want={0,-1,1,-1,2,3,4,-1,-1};
    check(rawSolve(g)==want && rawMoves(g[2],want)==V({5,6}) &&
          rawMoves(g[3],want)==V{2} && rawMoves(g[6],want)==V{1},"mate and draw policies");
    V r=initial(g);
    vector<Witness> proofs;
    for (int h=1;h<=10;++h) r=refine(g,r,h,proofs);
    auto m=project(g,r);
    auto d=solve(m);
    auto err=compare(g,want,r,m,d,{});
    check(!err.moves && !err.distance && !err.options && !proofs.empty(),"fixed point");
    Graph other=g;
    other[2].edges.pop_back();
    check(compare(other,rawSolve(other),r,m,d,{}).options==1,"option mismatch");
    other[2].edges={{7,4}};
    check(compare(other,rawSolve(other),r,m,d,{}).missing==1,"lost preferred move");
    Counts c;
    c.add(3,{0,1}); c.add(3,{0}); c.add(3,{0});
    check(c.predict(0,false)==1 && c.predict(1,false)==0 &&
          c.predict(1,true)==-1 && c.predict(2,false)==-1,"unanimity");
    // Same visible depth, different third ply. Replacing an outgoing move
    // of a live leaf cannot change the input. A terminal leaf is different.
    Graph toy={{LIVE,{{1,1}}},{LIVE+1,{{1,2}}},{LIVE,{{1,3}}},
               {LIVE+1,{{1,2}}},{MATE+1,{}}};
    auto before=visible(toy);
    toy[2].edges={{1,4}};
    auto after=visible(toy);
    check(before.shapes[before.index[0]]==after.shapes[after.index[0]] &&
          before.shapes[before.index[1]]!=after.shapes[after.index[1]],"visible boundary");
    Learner sample;
    sample.questions={{257,1},{257,2},{258,3},{272,4},{272,5}};
    check(mask(sample,{2,257,258,272})==V({0,1}) && mask(sample,{2,258}).empty(),"mask");
    auto w=fixture();
    auto learned=fit(w.g);
    auto v=visible(w.g);
    check(learned.predict({255}).missing[R2],"unseen keys");
    // A different order of states and moves must not change a structural
    // input. Duplicate moves to a role must not affect it either.
    Graph perm=w.g;
    reverse(perm.begin(),perm.end());
    for (auto& n:perm) {
        for (auto& e:n.edges) e.to=sizeOf(perm)-1-e.to;
        reverse(n.edges.begin(),n.edges.end());
        if (!n.edges.empty()) n.edges.push_back(n.edges.front());
    }
    auto shuffledViews=visible(perm);
    for (int i=0;i<sizeOf(perm);++i)
        check(v.shapes[v.index[i]]==shuffledViews.shapes[shuffledViews.index[sizeOf(perm)-1-i]],
              "input depends on state IDs, move order or multiplicity");
    // Test-only positive control. With the answer inside the key, fitting
    // and reading the same synthetic examples must answer every question.
    Table156 leaked;
    for (int i=3;i<sizeOf(w.g);++i) {
        V key{v.index[i]},y;
        for (int j:options(w.g[i],v.index)) {
            key.push_back(j);
            y.push_back(learned.ids.at(v.shapes[j]));
        }
        leaked[key].add(sizeOf(learned.questions),y);
    }
    for (auto& [k,row]:leaked) for (int q=0;q<sizeOf(row.yes);++q)
        check(row.predict(q,false)!=0,"test-only R3");
    for (int wk:{42,41}) {
        Pos p=position({wk,56,48,1},4);
        List l; legal(p,l);
        V moves;
        for (int i=0;i<l.n;++i) moves.push_back((l.m[i]/64)%64);
        distinct(moves);
        check(inCheck(p) && moves==(wk==42?V{48,57}:V{57}),"a7 split");
    }
}
void rookCheck(const World& w) {
    check(w.g.size()==399113,"rook enumeration");
    int active=0;
    for (auto& n:w.g) active+=!n.edges.empty();
    check(active==398828,"rook terminal counts");
}
} // namespace study156

int main(int argc,char** argv) try {
    using namespace study156;
    init();
    string mode=argc==2?argv[1]:"";
    if (mode=="--test") {
        tests();
        cout<<"tests passed\n";
    } else if (mode=="--smoke") {
        auto rook=build(4);
        rookCheck(rook);
        auto v=visible(rook.g);
        check(v.shapes.size()==47,"rook R2");
        emit("rook_check",rook.g.size(),v.shapes.size());
        auto w=fixture();
        planning(w);
        transfer(fit(w.g),w);
    } else if (mode=="--full") {
        Learner model;
        {
            auto rook=build(4);
            rookCheck(rook);
            planning(rook);
            model=fit(rook.g);
        }
        transfer(model,build(5));
    } else throw invalid_argument("expected --test, --smoke or --full");
    if (!cout.flush()) return 2;
    return 0;
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
