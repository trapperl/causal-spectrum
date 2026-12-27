// 154. Integer contextual roles learn chess from terminal results.
// Rule primitives, search, random streams, draw handling and the serve
// protocol follow results/play-and-tell/training/chess_practice_original.cpp.
// No dependency on its evaluator, training routine or model files.
#include <filesystem>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using namespace std;
typedef uint64_t U;

static U mix(U x){ x+=0x9e3779b97f4a7c15ull; x=(x^(x>>30))*0xbf58476d1ce4e5b9ull; x=(x^(x>>27))*0x94d049bb133111ebull; return x^(x>>31); }
struct Rng{ U s; explicit Rng(U a):s(mix(a)){} U next(){ s+=0x9e3779b97f4a7c15ull; return mix(s);} int below(int n){ return int(next()%U(n)); } };

// ---------------------------------------------------------------- rules
static vector<int> RAY[64][8], KN[64], KG[64];
static U ZP[13][64], ZT, ZR[16], ZE[65];
static void init(){
  int d[8][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}}, h[8][2]={{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
  for(int i=0;i<64;i++){ int x=i&7,y=i>>3;
    for(int k=0;k<8;k++){ int a=x+d[k][0],b=y+d[k][1]; bool first=true;
      while(a>=0&&a<8&&b>=0&&b<8){ RAY[i][k].push_back(a+8*b); if(first) KG[i].push_back(a+8*b); first=false; a+=d[k][0]; b+=d[k][1]; }
      a=x+h[k][0]; b=y+h[k][1]; if(a>=0&&a<8&&b>=0&&b<8) KN[i].push_back(a+8*b); } }
  Rng r(20261226); for(auto &a:ZP) for(U &z:a) z=r.next(); ZT=r.next(); for(U &z:ZR) z=r.next(); for(U &z:ZE) z=r.next();
}
struct Pos{ int8_t b[64]; int turn, k[2], rights, ep, half; U key;
  int king(int s)const{ return k[s<0]; } };
static U fullKey(const Pos&p){ U z=0; for(int i=0;i<64;i++) if(p.b[i]) z^=ZP[p.b[i]+6][i]; if(p.turn<0) z^=ZT; return z^ZR[p.rights]^ZE[p.ep+1]; }
static Pos start(){ Pos p{}; int r[8]={4,2,3,5,6,3,2,4}; for(int i=0;i<8;i++){ p.b[i]=r[i]; p.b[8+i]=1; p.b[48+i]=-1; p.b[56+i]=-r[i]; } p.turn=1; p.k[0]=4; p.k[1]=60; p.rights=15; p.ep=-1; p.half=0; p.key=fullKey(p); return p; }
static bool attacked(const int8_t*b,int i,int s){
  int q=i-8*s; if(q>=0&&q<64){ if((i&7)>0&&b[q-1]==s) return true; if((i&7)<7&&b[q+1]==s) return true; }
  for(int j:KN[i]) if(b[j]==2*s) return true;
  for(int k=0;k<8;k++){ bool first=true; for(int j:RAY[i][k]){ int v=b[j]*s; if(v){ if(v==5||v==(k<4?4:3)||(v==6&&first)) return true; break; } first=false; } }
  return false; }
static bool inCheck(const Pos&p){ return attacked(p.b,p.king(p.turn),-p.turn); }
struct List{ int m[256]; int n=0; void add(int x){ m[n++]=x; } };
static void pawn(List&a,int i,int j){ if(j>=8&&j<56) a.add(i+64*j); else for(int t=5;t>=2;t--) a.add(i+64*j+4096*t); }
static void pseudo(const Pos&p,List&a,bool loud){
  const int8_t*b=p.b; int s=p.turn;
  for(int i=0;i<64;i++){ int t=b[i]*s; if(t<=0) continue;
    if(t==1){ int one=i+8*s; if(!b[one]&&(!loud||one<8||one>=56)) pawn(a,i,one);
      if(!loud&&!b[one]&&(i>>3)==(s==1?1:6)&&!b[one+8*s]) a.add(i+64*(one+8*s));
      for(int j=one-1;j<=one+1;j+=2){ if(abs((j&7)-(i&7))!=1) continue; if(b[j]*s<0||(j==p.ep&&!b[j]&&b[j-8*s]==-s)) pawn(a,i,j); }
    }else if(t==2||t==6){ for(int j:(t==2?KN[i]:KG[i])) if(loud?b[j]*s<0:b[j]*s<=0) a.add(i+64*j);
      if(!loud&&t==6&&i==(s==1?4:60)){ int c=s==1?p.rights:p.rights>>2;
        if((c&1)&&!b[i+1]&&!b[i+2]&&b[i+3]==4*s) a.add(i+64*(i+2));
        if((c&2)&&!b[i-1]&&!b[i-2]&&!b[i-3]&&b[i-4]==4*s) a.add(i+64*(i-2)); }
    }else for(int k=t==3?4:0;k<(t==4?4:8);k++) for(int j:RAY[i][k]){ if(b[j]*s<0||(!loud&&!b[j])) a.add(i+64*j); if(b[j]) break; }
  } }
static Pos play(const Pos&p,int m){
  Pos q=p; int i=m&63,j=(m>>6)&63,t=m>>12,s=p.turn,src=p.b[i],dst=p.b[j];
  auto put=[&](int sq,int v){ if(q.b[sq]) q.key^=ZP[q.b[sq]+6][sq]; q.b[sq]=v; if(v) q.key^=ZP[v+6][sq]; };
  q.key^=ZR[p.rights]^ZE[p.ep+1]; put(i,0); put(j,t?t*s:src); q.ep=-1;
  if(src==6*s){ q.k[s<0]=j; q.rights&=s==1?12:3; if(abs(i-j)==2){ put(j>i?i+3:i-4,0); put((i+j)/2,4*s); } }
  else if(src==s){ if(j==p.ep) put(j-8*s,0); if(abs(i-j)==16) q.ep=(i+j)/2; }
  if(i==7||j==7) q.rights&=14;
  if(i==0||j==0) q.rights&=13;
  if(i==63||j==63) q.rights&=11;
  if(i==56||j==56) q.rights&=7;
  q.turn=-s; q.half=(src==s||dst)?0:p.half+1; q.key^=ZT^ZR[q.rights]^ZE[q.ep+1]; return q; }
static bool ok(const Pos&p,int m,Pos&q){
  int i=m&63,j=(m>>6)&63; if(p.b[i]==6*p.turn&&abs(i-j)==2&&(inCheck(p)||attacked(p.b,(i+j)/2,-p.turn))) return false;
  q=play(p,m); return !attacked(q.b,q.king(p.turn),-p.turn); }
static void legal(const Pos&p,List&a){ List c; pseudo(p,c,false); Pos q; for(int k=0;k<c.n;k++) if(ok(p,c.m[k],q)) a.add(c.m[k]); }
static U perft(const Pos&p,int d){ if(!d) return 1; List a; pseudo(p,a,false); U n=0; Pos q; for(int k=0;k<a.n;k++) if(ok(p,a.m[k],q)) n+=perft(q,d-1); return n; }
static bool bare(const Pos&p){ int minors=0; for(int i=0;i<64;i++){ int t=abs(p.b[i]); if(t==1||t>=4&&t<=5) return false; if(t==2||t==3) minors++; } return minors<2; }

// An address is a token on a square, rank-reflected for Black.
constexpr int N=6*64;
using Partition=array<int,N>;
static int address(int t,int sq){ return (t-1)*64+sq; }
static bool valid(int a){ return a>=8 && (a<56 || (a>=64 && a<N)); }
static int addr(int v,int sq){ return address(abs(v),v<0?sq^56:sq); }
struct Edge { int dx,dy,to; }; // horizontal reflection is invisible
using Row=vector<int>;
using Graph=array<array<vector<Edge>,2>,N>;

// Complete, deliberately restricted movement tests. One token, empty
// intervening squares, the destination vacant or occupied by an adversary.
// These ask about movement, NOT legality in check, castling or en passant.
static Graph geometry(){
  Graph g;
  for(int a=0;a<N;a++) if(valid(a)){
    int i=a%64,t=1+a/64;
    Pos p{}; p.turn=1; p.ep=-1; p.b[i]=t;
    for(int j=0;j<64;j++) if(i!=j) for(int contact=0;contact<2;contact++){
      p.b[j]=-contact;
      List l; pseudo(p,l,false);
      for(int k=0;k<l.n;k++) if(((l.m[k]>>6)&63)==j){
        int promotion=l.m[k]>>12;
        int to=address(promotion?promotion:t,j);
        if(!valid(to)) throw logic_error("invalid edge");
        g[a][contact].push_back({abs(i%8-j%8),j/8-i/8,to});
      }
      p.b[j]=0;
    }
  }
  return g;
}

// Compare exact conditional distributions, without losing multiplicity.
// The caller keeps the unnormalised edges and separates the two probes.
static Row primitive(const map<pair<int,int>,int>& counts){
  int d=0;
  for(auto& e:counts) d=gcd(d,e.second);
  Row r{int(counts.size())};
  for(auto& e:counts) r.insert(r.end(),{e.first.first,e.first.second,e.second/d});
  return r;
}
static Row signature(const Graph&g,int a,const Partition* before){
  if(!before){
    // Coarse support of capture shapes. Ignore length beyond one step
    // except for the distinction between a ray and a leap.
    set<int> shapes;
    for(auto e:g[a][1]){
      int y=abs(e.dy);
      shapes.insert((e.dx>0)+2*(y>0)+4*(max(e.dx,y)>1)
                    +8*(e.dx*y!=0 && e.dx!=y));
    }
    return Row(shapes.begin(),shapes.end());
  }
  Row r{(*before)[a]};
  for(auto& probe:g[a]){
    map<pair<int,int>,int> counts;
    for(auto e:probe) ++counts[{16*e.dx+e.dy+7,(*before)[e.to]}];
    Row part=primitive(counts);
    r.insert(r.end(),part.begin(),part.end());
  }
  return r;
}
struct Roles {
  Partition coarse{},fine{},single{},permuted{};
  vector<Partition> levels;
  int size=0,base=0,detail=0;
  vector<int> sizes;
  struct Witness { int round,a,b,contact,dx,dy,child,left,right; };
  vector<Witness> witnesses;

  Roles(){
    Graph g=geometry();
    coarse.fill(-1);
    vector<int> active;
    for(int a=0;a<N;a++) if(valid(a)) active.push_back(a);
    size=int(active.size());
    for(int round=0;;round++){
      map<Row,int> ids;
      Partition next; next.fill(-1);
      for(int a:active){
        Row r=signature(g,a,round?&fine:nullptr);
        next[a]=ids.emplace(move(r),int(ids.size())).first->second;
      }
      int n=int(ids.size());
      if(round && next==fine) break;
      if(round){
        // One distinguishing outcome per new child after the first.
        set<int> visited;
        map<int,int> reps;
        for(int b:active) if(visited.insert(next[b]).second){
          int a=reps.emplace(fine[b],b).first->second;
          if(a==b) continue;
          bool found=false;
          for(int q=0;q<2 && !found;q++){
            map<tuple<int,int,int>,array<int,2>> counts;
            for(int z:{a,b}) for(auto e:g[z][q])
              counts[{e.dx,e.dy,fine[e.to]}][z==b]++;
            for(auto& [tag,c]:counts) if(c[0]*g[b][q].size()!=c[1]*g[a][q].size()){
              auto [dx,dy,child]=tag;
              witnesses.push_back({round,a,b,q,dx,dy,child,c[0],c[1]});
              found=true; break;
            }
          }
          if(!found) throw logic_error("missing split witness");
        }
      }else{ coarse=next; base=n; }
      fine=next; detail=n; sizes.push_back(n);
      levels.push_back(next);
      if(round>N) throw logic_error("nonterminating refinement");
    }
    iota(single.begin(),single.end(),0);
    auto perm=active;
    Rng rng(15400001);
    for(int i=size-1;i>0;i--) swap(perm[i],perm[rng.below(i+1)]);
    for(int i=0;i<size;i++){
      permuted[active[i]]=perm[i];
    }
  }
};
static const Roles& roles(){ static const Roles r; return r; }

// Raw counts for the original addresses are never discarded when pooling.
// Outcomes are final game results viewed by the owner of the token.
struct Results {
  int64_t w=0,d=0,l=0;
  void record(int y){ if(y>0) w++; else if(y<0) l++; else d++; }
  void add(const Results& b){ w+=b.w; d+=b.d; l+=b.l; }
  int64_t n()const{return w+d+l;}
  int estimate(int scale,int reserve)const{
    return int((w-l)*scale/(n()+reserve));
  }
};
struct Evidence {
  array<Results,N> surplus{},location{};
  // Prequential score by movement family and refinement level. Never
  // score an observation against a table that already contains it.
  vector<array<int64_t,N>> quality=vector<array<int64_t,N>>(roles().levels.size());
  Partition chosen()const{
    Partition h{};
    for(int k=0;k<roles().base;k++)
      for(int d=1;d<int(quality.size());d++)
        if(quality[d][k]>quality[h[k]][k]) h[k]=d;
    return h;
  }
  void update(const Evidence&fresh){
    const auto&r=roles();
    for(size_t d=0;d<r.levels.size();d++){
      const auto& key=r.levels[d];
      array<Results,N> earlier{};
      for(int a=0;a<N;a++) if(valid(a)) earlier[key[a]].add(location[a]);
      for(int a=0;a<N;a++) if(valid(a)){
        auto prev=earlier[key[a]],now=fresh.location[a];
        int direction=(prev.w>prev.l)-(prev.w<prev.l);
        quality[d][r.coarse[a]]+=direction*(now.w-now.l);
      }
    }
    for(int a=0;a<N;a++){
      surplus[a].add(fresh.surplus[a]); location[a].add(fresh.location[a]);
    }
  }
  void observe(const Pos&p,int y,U seed){
    const auto& base=roles().coarse;
    array<int,N> delta{};
    for(int i=0;i<64;i++) if(int v=p.b[i]) delta[base[addr(v,i)]]+=v>0?1:-1;
    int imbalance=0;
    for(int k=0;k<roles().base;k++) imbalance+=abs(delta[k]);
    // One unmatched unit, all other role inventories level. Sample one
    // address on the richer side, so eight pawns cannot cast eight votes.
    Rng rng(seed);
    int picked=-1,sign=0,seen=0;
    for(int i=0;i<64;i++) if(int v=p.b[i]){
      int s=v>0?1:-1,a=addr(v,i),diff=delta[base[a]];
      if(p.b[i^56]==-v) continue; // identical addresses cancel
      if(imbalance==1 && diff==s && !rng.below(++seen)){ picked=a; sign=s; }
      // For the location question require equal stock of this role.
      if(!diff) location[a].record(s*y);
    }
    if(picked>=0) surplus[picked].record(sign*y);
  }
};

struct Model {
  array<int,N> table{};
  array<int,7> order{};
};
static pair<Partition,Partition> groups(const Evidence&e,const string& mode){
  const auto&r=roles();
  if(mode=="single") return {r.single,r.single};
  if(mode=="coarse") return {r.coarse,r.coarse};
  if(mode=="mirror") return {r.coarse,r.fine};
  if(mode!="real" && mode!="shuffle")
    throw invalid_argument("unknown control");
  Partition h=e.chosen(),b{},f{};
  // Each level refines the previous partition. Families may select
  // different horizons. Intern (level, class) pairs to prevent collisions.
  map<pair<int,int>,int> ids;
  for(int a=0;a<N;a++) if(valid(a)){
    int u=mode=="shuffle"?r.permuted[a]:a;
    b[a]=r.coarse[u];
    int d=h[b[a]];
    f[a]=ids.emplace(make_pair(d,r.levels[d][u]),int(ids.size())).first->second;
  }
  return {b,f};
}
static Model fit(const Evidence&e,const string& mode="real"){
  auto [b,f]=groups(e,mode);
  array<Results,N> material{},local{};
  for(int a=0;a<N;a++) if(valid(a)){
    material[b[a]].add(e.surplus[a]);
    local[f[a]].add(e.location[a]);
  }
  Model m;
  for(int a=0;a<N;a++) if(valid(a)){
    // Bounded signed WDL contrasts. Unseen cells contribute zero.
    m.table[a]=material[b[a]].estimate(8192,32)+local[f[a]].estimate(2048,64);
  }
  // Keep capture ordering identical across valuation controls.
  if(mode!="real") m.order=fit(e).order;
  else for(int a=0;a<N;a++) if(valid(a))
    m.order[1+a/64]=material[b[a]].estimate(8192,32);
  return m;
}
static int judge(const Pos&p,const Model&w){
  int v=0;
  for(int i=0;i<64;i++) if(int t=p.b[i]) v+=t>0?w.table[addr(t,i)]:-w.table[addr(t,i)];
  return v*p.turn;
}

// ---------------------------------------------------------------- looking ahead
static const int MATE=1000000, INF=2000000;
struct Mind{ const Model&w; vector<U> seen; U nodes=0; explicit Mind(const Model&a):w(a){}
  int worth(int t)const{ return t==6?100000:t?w.order[t]:0; }
  void order(const Pos&p,List&a,int first){ int v[256]; for(int k=0;k<a.n;k++){ int m=a.m[k]; int t=abs(p.b[(m>>6)&63]); v[k]=m==first?INF:(t?16*max(1,worth(t))+64-abs(p.b[m&63]):0)+((m>>12)?16*worth(m>>12):0); }
    for(int i=1;i<a.n;i++){ int m=a.m[i],x=v[i],j=i; while(j&&v[j-1]<x){ a.m[j]=a.m[j-1]; v[j]=v[j-1]; j--; } a.m[j]=m; v[j]=x; } }
  // Follow captures until the position is quiet. After two of them only a
  // recapture on the same square counts, which keeps every line short.
  int calm(const Pos&p,int lo,int hi,int d,int at){ nodes++; int best=judge(p,w); if(best>=hi||d>=8) return best; lo=max(lo,best);
    List a; pseudo(p,a,true); if(d>=2){ int n=0; for(int k=0;k<a.n;k++) if(((a.m[k]>>6)&63)==at) a.m[n++]=a.m[k]; a.n=n; }
    order(p,a,0); Pos q; for(int k=0;k<a.n;k++) if(ok(p,a.m[k],q)){ int v=-calm(q,-hi,-lo,d+1,(a.m[k]>>6)&63); if(v>best){ best=v; if(v>lo) lo=v; if(lo>=hi) break; } } return best; }
  int look(const Pos&p,int d,int lo,int hi,int ply,vector<int>*line){ if(line) line->clear();
    if(p.half>=100||bare(p)) return 0; for(size_t i=seen.size();i-->0;) if(seen[i]==p.key) return 0;
    if(d<=0) return calm(p,lo,hi,0,-1); nodes++;
    List a; pseudo(p,a,false); order(p,a,0); int best=-INF; Pos q; seen.push_back(p.key); vector<int> sub;
    for(int k=0;k<a.n;k++) if(ok(p,a.m[k],q)){ int v=-look(q,d-1,-hi,-lo,ply+1,line?&sub:nullptr); if(v>best){ best=v; if(line){ line->assign(1,a.m[k]); line->insert(line->end(),sub.begin(),sub.end()); } if(v>lo) lo=v; if(lo>=hi) break; } }
    seen.pop_back(); if(best==-INF) return inCheck(p)?-MATE+ply:0; return best; }
  // Ties are broken by the game's own random stream, never by move order.
  int pick(const Pos&p,int d,Rng&r,int*score=nullptr,vector<int>*line=nullptr,int*second=nullptr,int*secondScore=nullptr){
    List a; legal(p,a); for(int i=a.n-1;i>0;i--) swap(a.m[i],a.m[r.below(i+1)]); order(p,a,0);
    int best=-INF,move=0,b2=-INF,m2=0; seen.push_back(p.key); vector<int> sub;
    for(int k=0;k<a.n;k++){ Pos q=play(p,a.m[k]); int lo=second?-INF:best; int v=-look(q,d-1,-INF,-lo,1,line?&sub:nullptr);
      if(v>best){ b2=best; m2=move; best=v; move=a.m[k]; if(line){ line->assign(1,move); line->insert(line->end(),sub.begin(),sub.end()); } } else if(v>b2){ b2=v; m2=a.m[k]; } }
    seen.pop_back(); if(score) *score=best; if(second){ *second=m2; *secondScore=b2; } return move; }
};
// Keep one pre-move position per fitting game, uniformly drawn from the
// first 64 plies after the opening. Sampling has its own random stream.
struct Example { Pos p{}; int winner=0; };
static int game(const Model&white,const Model&black,int depth,U seed,int opening,
                Example* sample=nullptr, int twin=0){
  Rng r(seed); Pos p;
  for(;;){
    p=start();
    for(int k=0;k<opening;k++){
      List a; legal(p,a); if(!a.n) break;
      p=play(p,a.m[r.below(a.n)]);
    }
    List a; legal(p,a); if(a.n && !inCheck(p)) break;
  }
  Mind x(white),y(black);
  vector<U> hist;
  Rng tie(seed*2+1+twin),sampler(mix(seed+73+twin));
  for(int ply=0;ply<240;ply++){
    List a; legal(p,a);
    if(!a.n) return inCheck(p)?-p.turn:0;
    if(p.half>=100 || bare(p) || count(hist.begin(),hist.end(),p.key)>=2) return 0;
    if(sample && ply<64 && !sampler.below(ply+1)) sample->p=p;
    hist.push_back(p.key);
    Mind&m=p.turn>0?x:y; m.seen.clear();
    for(size_t i=0;i+1<hist.size();i++)
      if(count(hist.begin(),hist.end()-1,hist[i])>=2) m.seen.push_back(hist[i]);
    p=play(p,m.pick(p,depth,tie));
  }
  return 0;
}

// Paired validation games have the same opening and tie stream, colors swapped.
// Self-play collection uses two independent tie streams per opening.
static Results batch(const Model&a,const Model&b,int depth,int pairs,U seed,
                     int threads,Evidence* learn=nullptr){
  vector<Example> rows(2*pairs);
  atomic<int> next{0};
  auto work=[&]{
    for(int i;(i=next++)<2*pairs;){
      U s=mix(seed+i/2);
      int k=6+int(s%5);
      rows[i].winner=game(i%2?b:a,i%2?a:b,depth,s,k,learn?&rows[i]:nullptr,learn?i%2:0);
    }
  };
  vector<thread> workers;
  for(int t=0;t<threads;t++) workers.emplace_back(work);
  for(auto& th:workers) th.join();
  Results score;
  for(int i=0;i<2*pairs;i++){
    score.record(i%2?-rows[i].winner:rows[i].winner);
    if(learn) learn->observe(rows[i].p,rows[i].winner,mix(seed*2+i));
  }
  return score;
}

static void save(const string&path,const Evidence&e){
  ofstream out;
  out.exceptions(ios::failbit|ios::badbit);
  out.open(path+".tmp");
  out<<"roles154-v2\n";
  for(auto& q:e.quality){
    for(int k=0;k<roles().base;k++) out<<q[k]<<' ';
    out<<'\n';
  }
  for(int a=0;a<N;a++) if(valid(a)){
    out<<a;
    for(auto x:{e.surplus[a],e.location[a]}) out<<' '<<x.w<<' '<<x.d<<' '<<x.l;
    out<<'\n';
  }
  out.close();
  filesystem::rename(path+".tmp",path);
}
static Evidence load(const string&path){
  ifstream in(path);
  string tag;
  if(!(in>>tag)||tag!="roles154-v2") throw runtime_error("expected 154 evidence");
  Evidence e;
  for(auto& q:e.quality) for(int k=0;k<roles().base;k++)
    if(!(in>>q[k]) || q[k]<-1000000000000LL || q[k]>1000000000000LL)
      throw runtime_error("bad refinement score");
  for(int a=0;a<N;a++) if(valid(a)){
    int index=-1;
    if(!(in>>index)||index!=a) throw runtime_error("wrong address");
    for(Results* r:{&e.surplus[a],&e.location[a]})
      for(auto v:{&r->w,&r->d,&r->l})
        if(!(in>>*v)||*v<0||*v>1000000000) throw runtime_error("bad count");
  }
  if(in>>tag) throw runtime_error("trailing evidence");
  return e;
}
static string structure(){
  const auto&r=roles();
  ostringstream out;
  out<<"\"addresses\":"<<r.size<<",\"coarse_classes\":"<<r.base
     <<",\"fine_classes\":"<<r.detail<<",\"class_counts\":[";
  for(size_t i=0;i<r.sizes.size();i++) out<<(i?",":"")<<r.sizes[i];
  out<<"],\"splits\":"<<r.witnesses.size();
  if(!r.witnesses.empty()){
    auto x=r.witnesses.back();
    out<<",\"last_witness\":["<<x.round<<','<<x.a<<','<<x.b<<','<<x.contact
       <<','<<x.dx<<','<<x.dy<<','<<x.child<<','<<x.left<<','<<x.right<<']';
  }
  return out.str();
}
static string coverage(const Evidence&e){
  int single=0,changed=0,pooled=0;
  Results s,l;
  Model model=fit(e),without=fit(e,"single");
  auto [base,detail]=groups(e,"real");
  set<int> received,selected;
  int beyond=0;
  for(int a=0;a<N;a++) if(valid(a)){
    s.add(e.surplus[a]); l.add(e.location[a]);
    int64_t extra=0;
    selected.insert(detail[a]);
    bool transferred=false;
    for(int b=0;b<N;b++) if(valid(b) && b!=a){
      if(base[a]==base[b]) extra+=e.surplus[b].n();
      if(detail[a]==detail[b]){
        extra+=e.location[b].n();
        if(b!=(a^7) && e.location[b].n()) transferred=true;
      }
    }
    beyond+=transferred;
    if(extra>0) pooled++;
    if(e.surplus[a].n()+e.location[a].n()>0) single++;
    if(e.surplus[a].n()>0) received.insert(roles().coarse[a]);
    changed+=model.table[a]!=without.table[a];
  }
  ostringstream out;
  auto h=e.chosen();
  out<<"\"selected_depths\":[";
  for(int k=0;k<roles().base;k++) out<<(k?",":"")<<h[k];
  out<<"],\"selected_classes\":"<<selected.size()
     <<",\"merges_beyond_reflection\":"<<roles().size/2-int(selected.size())
     <<",\"addresses_with_nonmirror_location_evidence\":"<<beyond
     <<",\"surplus_samples\":"<<s.n()<<",\"location_observations\":"<<l.n()
     <<",\"surplus_classes\":"<<received.size()<<",\"direct_addresses\":"<<single
     <<",\"pooled_addresses\":"<<pooled<<",\"different_values\":"<<changed;
  return out.str();
}

// New candidates are obtained by rebuilding the two conditional tables
// from accumulated observations. Only fresh, disjoint openings can promote
// a candidate. Rejected observations remain available to the next round.
static void train(const string& dir,int seconds,int threads,int depth,U seed,int fixed=0){
  if(!filesystem::is_directory(dir)||!filesystem::is_empty(dir))
    throw runtime_error("need an empty output folder");
  auto t0=chrono::steady_clock::now();
  auto used=[&]{return chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now()-t0).count();};
  ofstream log;
  log.exceptions(ios::failbit|ios::badbit); log.open(dir+"/history.jsonl");
  Evidence all,best;
  Model champion=fit(best);
  vector<Model> archive{champion};
  Rng r(seed);
  U next=mix(seed)>>8;
  auto fresh=[&](int pairs){U x=next; next+=pairs; return x;};
  int round=0,accepted=0;
  int64_t games=0,fitGames=0;
  const int pairs=fixed?32:1024,checks=fixed?16:400,prior=fixed?8:200;
  do {
    ++round;
    Evidence block;
    auto sample=batch(champion,champion,depth,pairs,fresh(pairs),threads,&block);
    all.update(block);
    fitGames+=sample.n();
    Model candidate=fit(all);
    auto t=batch(candidate,champion,depth,checks,fresh(checks),threads);
    auto& old=archive[r.below(int(archive.size()))];
    U validation=fresh(prior);
    auto c=batch(candidate,old,depth,prior,validation,threads);
    auto b=batch(champion,old,depth,prior,validation,threads);
    games+=sample.n()+t.n()+c.n()+b.n();
    int64_t net=t.w-t.l;
    bool take=net>0 && net*net>2*(t.w+t.l) && c.w-c.l>=b.w-b.l-20;
    if(take){
      best=all; champion=candidate; archive.push_back(champion); accepted=round;
    }
    if(take||round==1) save(dir+"/best.txt",best);
    log<<"{\"round\":"<<round<<",\"seconds\":"<<used()<<",\"games\":"<<games
       <<",\"sample_draws\":"<<sample.d<<",\"wins\":"<<t.w<<",\"draws\":"<<t.d
       <<",\"losses\":"<<t.l<<",\"old\":"<<c.w-c.l<<",\"old_best\":"<<b.w-b.l
       <<",\"accepted\":"<<(take?"true":"false")<<"}"<<endl;
  }while(fixed?round<fixed:used()<seconds);
  save(dir+"/latest.txt",all);
  ofstream out;
  out.exceptions(ios::failbit|ios::badbit); out.open(dir+"/training.json");
  out<<"{\"seed\":"<<seed<<",\"seconds\":"<<used()<<",\"threads\":"<<threads
     <<",\"depth\":"<<depth<<",\"rounds\":"<<round<<",\"games\":"<<games
     <<",\"champions\":"<<archive.size()-1<<",\"selected_round\":"<<accepted
     <<",\"fit_games\":"<<fitGames<<",\"selected_fit_games\":"<<accepted*2LL*pairs
     <<','<<structure()<<','<<coverage(best)<<"}"<<endl;
}
static string uci(int m){ if(!m) return "-"; string s; for(int q:{m&63,(m>>6)&63}){ s+=char('a'+(q&7)); s+=char('1'+(q>>3)); } if(m>>12) s+=" pnbrqk"[m>>12]; return s; }
// One request per line: all moves since the start, as integers. The answer is
// the chosen move, its score, the runner-up, its score and the expected line.
static void serve(const Model&w,int depth){ string s; while(getline(cin,s)){ if(s=="Q") break; istringstream in(s); Pos p=start(); vector<U> hist{p.key}; U seed=0; int m;
    while(in>>ws && !in.eof()){ if(!(in>>m)) throw runtime_error("bad move"); List a; legal(p,a); if(find(a.m,a.m+a.n,m)==a.m+a.n) throw runtime_error("illegal move in request"); p=play(p,m); hist.push_back(p.key); seed=mix(seed^U(m)); }
    Mind x(w); for(size_t i=0;i+1<hist.size();i++) if(count(hist.begin(),hist.end(),hist[i])>=2) x.seen.push_back(hist[i]);
    Rng r(seed); int v=0,m2=0,v2=0; vector<int> line; m=x.pick(p,depth,r,&v,&line,&m2,&v2);
    cout<<m<<' '<<v<<' '<<m2<<' '<<v2; for(int k:line) cout<<' '<<k; cout<<endl; } }

static int number(const string& s,int hi){
  if(s.empty() || s.find_first_not_of("0123456789")!=string::npos)
    throw invalid_argument("expected positive integer");
  int n=stoi(s);
  if(n<1||n>hi) throw invalid_argument("out of range");
  return n;
}
#ifndef CHESS_REPAIR_TEST
int main(int argc,char**argv) try {
  init();
  vector<string> a(argv+1,argv+argc);
  if(a.size()==6 && (a[0]=="train"||a[0]=="test-rounds")){
    bool fixed=a[0]=="test-rounds";
    train(a[1],fixed?0:number(a[2],900),number(a[3],32),number(a[4],2),
          number(a[5],100000000),fixed?number(a[2],10):0);
  }else if((a.size()==3||a.size()==4) && a[0]=="serve"){
    serve(fit(load(a[1]),a.size()==4?a[3]:"real"),number(a[2],4));
  }else if(a.size()==1 && a[0]=="roles"){
    cout<<"{"<<structure()<<"}"<<endl;
  }else if(a.size()==2 && a[0]=="perft"){
    cout<<perft(start(),number(a[1],5))<<endl;
  }else throw invalid_argument("see CHESS-REPAIR.md");
  return 0;
}catch(const exception&e){ cerr<<e.what()<<endl; return 2; }
#endif
