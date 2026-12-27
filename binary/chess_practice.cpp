// Learn chess by playing itself. Only the rules are supplied.
//
// Every value in the judgment starts at ZERO, so a queen is worth nothing until
// winning games says otherwise. Each round tries many small integer changes,
// plays them in parallel against the current champion from paired random
// openings and keeps a change only if it wins more. No gradients, no floating
// point in play or learning, no human games.
//
//   practice OUT SECONDS THREADS DEPTH SEED [START]   learn
//   serve WEIGHTS DEPTH                         answer moves on stdin
//   think WEIGHTS DEPTH                         the same, with every move's score
//   notes WEIGHTS DEPTH GAMES SEED               its own games with its thoughts
//   match A B DEPTH GAMES SEED THREADS          paired games between two saves
//   perft DEPTH FEN-LIKE-MOVES...               rules check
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

// ---------------------------------------------------------------- learned judgment
// 5 piece values, then advance/center/reach for each kind, then a few patterns.
enum{ VAL=0, ADV=5, CEN=11, REACH=17, SHIELD=22, PASSED, PAIR, DOUBLED, TEMPO, HANG, OPENK, LATEK, NW };
static const char*NAME[NW]={"pawn","knight","bishop","rook","queen",
 "pawn_forward","knight_forward","bishop_forward","rook_forward","queen_forward","king_forward",
 "pawn_center","knight_center","bishop_center","rook_center","queen_center","king_center",
 "pawn_defends","knight_reach","bishop_reach","rook_reach","queen_reach",
 "king_pawn_cover","passed_pawn","bishop_pair","doubled_pawn","to_move","piece_attacked_by_pawn","king_attacked","king_center_late"};
typedef array<int,NW> W;
static int feature(const Pos&p,int*f){ // White minus Black counts of everything it can notice
  fill(f,f+NW,0); const int8_t*b=p.b; int file[2][8]={}, bishops[2]={}, big=0;
  for(int i=0;i<64;i++) if(abs(b[i])==1) file[b[i]<0][i&7]++; else if(b[i]&&abs(b[i])<6) big++;
  for(int i=0;i<64;i++){ int v=b[i]; if(!v) continue; int s=v>0?1:-1,t=abs(v),x=i&7,y=s>0?i>>3:7-(i>>3);
    int c=6-(abs(2*x-7)+abs(2*(i>>3)-7))/2+1; // 0..6, larger near the middle
    if(t<6) f[VAL+t-1]+=s;
    f[ADV+t-1]+=s*y;
    f[CEN+t-1]+=s*c;
    if(t==1){ int z=i+8*s; for(int d=-1;d<=1;d+=2) if(x+d>=0&&x+d<8&&z>=0&&z<64){ int u=b[z+d]*s; if(u>0) f[REACH]+=s; else if(u<-1&&u>-6) f[HANG]+=s; }
      bool free=true; for(int r=i+8*s;r>=0&&r<64&&free;r+=8*s) for(int d=-1;d<=1;d++) if(x+d>=0&&x+d<8&&b[r+d]==-s) free=false;
      if(free) f[PASSED]+=s*y; if(file[s<0][x]>1) f[DOUBLED]+=s;
    }else if(t<6){ int n=0,ek=p.king(-s),near=0;
      if(t==2){ for(int j:KN[i]){ if(b[j]*s<=0) n++; if(max(abs((j&7)-(ek&7)),abs((j>>3)-(ek>>3)))<=1) near++; } }
      else for(int k=t==3?4:0;k<(t==4?4:8);k++) for(int j:RAY[i][k]){ if(b[j]*s<=0) n++; if(max(abs((j&7)-(ek&7)),abs((j>>3)-(ek>>3)))<=1) near++; if(b[j]) break; }
      f[REACH+t-1]+=s*n; f[OPENK]+=s*near; if(t==3) bishops[s<0]++;
    }else{ for(int d=-1;d<=1;d++){ int z=i+8*s+d; if(x+d>=0&&x+d<8&&z>=0&&z<64&&b[z]==s) f[SHIELD]+=s; } if(big<=6) f[LATEK]+=s*c; } }
  f[PAIR]=(bishops[0]>1)-(bishops[1]>1); f[TEMPO]=p.turn; return big; }
static int judge(const Pos&p,const W&w){ int f[NW]; feature(p,f); int v=0; for(int i=0;i<NW;i++) v+=f[i]*w[i]; return v*p.turn; }

// ---------------------------------------------------------------- looking ahead
static const int MATE=1000000, INF=2000000;
struct Mind{ const W&w; vector<U> seen; U nodes=0; explicit Mind(const W&a):w(a){}
  int worth(int t)const{ return t==6?100000:t?w[VAL+t-1]:0; }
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
  int pick(const Pos&p,int d,Rng&r,int*score=nullptr,vector<int>*line=nullptr,int*second=nullptr,int*secondScore=nullptr,vector<pair<int,int>>*all=nullptr){
    List a; legal(p,a); for(int i=a.n-1;i>0;i--) swap(a.m[i],a.m[r.below(i+1)]); order(p,a,0);
    int best=-INF,move=0,b2=-INF,m2=0; seen.push_back(p.key); vector<int> sub;
    for(int k=0;k<a.n;k++){ Pos q=play(p,a.m[k]); int lo=second?-INF:best; int v=-look(q,d-1,-INF,-lo,1,line?&sub:nullptr); if(all) all->push_back({v,a.m[k]});
      if(v>best){ b2=best; m2=move; best=v; move=a.m[k]; if(line){ line->assign(1,move); line->insert(line->end(),sub.begin(),sub.end()); } } else if(v>b2){ b2=v; m2=a.m[k]; } }
    seen.pop_back(); if(score) *score=best; if(second){ *second=m2; *secondScore=b2; } return move; }
};
// One game. +1 White, -1 Black, 0 draw. A long game is a draw.
static int game(const W&white,const W&black,int depth,U seed,int opening){
  Rng r(seed); Pos p; for(;;){ p=start(); int k=0; for(;k<opening;k++){ List a; legal(p,a); if(!a.n) break; p=play(p,a.m[r.below(a.n)]); } List a; legal(p,a); if(a.n&&!inCheck(p)) break; }
  Mind x(white),y(black); vector<U> hist; Rng tie(seed*2+1);
  for(int ply=0;ply<240;ply++){ List a; legal(p,a); if(!a.n) return inCheck(p)?-p.turn:0; if(p.half>=100||bare(p)) return 0;
    if(count(hist.begin(),hist.end(),p.key)>=2) return 0; hist.push_back(p.key);
    Mind&m=p.turn>0?x:y; m.seen.clear(); // seen twice before counts as a draw in the search
    for(size_t i=0;i+1<hist.size();i++) if(count(hist.begin(),hist.end()-1,hist[i])>=2) m.seen.push_back(hist[i]);
    p=play(p,m.pick(p,depth,tie)); }
  return 0; }
struct Tally{ int w=0,d=0,l=0; int net()const{return w-l;} int n()const{return w+d+l;} };
// Every opening is played twice, once with each color.
static vector<Tally> duel(const vector<W>&a,const vector<W>&b,int depth,int pairs,U seed,int threads){
  int n=a.size(); vector<Tally> t(n); vector<int8_t> res(size_t(n)*pairs*2); atomic<size_t> next{0};
  auto work=[&]{ for(size_t i;(i=next++)<res.size();){ int k=i/(pairs*2),g=(i%(pairs*2))/2,side=i&1; U s=mix(seed+g); int open=6+int(s%5);
      const W&o=b.size()==1?b[0]:b[k]; res[i]=side?-game(o,a[k],depth,s,open):game(a[k],o,depth,s,open); } };
  vector<thread> pool; for(int i=0;i<threads;i++) pool.emplace_back(work); for(auto&x:pool) x.join();
  for(size_t i=0;i<res.size();i++){ Tally&x=t[i/(pairs*2)]; if(res[i]>0) x.w++; else if(res[i]<0) x.l++; else x.d++; } return t; }

static void save(const string&f,const W&w){ ofstream o(f); for(int i=0;i<NW;i++) o<<NAME[i]<<' '<<w[i]<<'\n'; }
static W load(const string&f){ W w{}; if(f=="zero") return w; ifstream i(f); if(!i) throw runtime_error("missing weights "+f); string s; int v,n=0; while(i>>s>>v){ int k=0; while(k<NW&&s!=NAME[k]) k++; if(k==NW) throw runtime_error("unknown value "+s); w[k]=v; n++; } if(n!=NW) throw runtime_error("incomplete weights"); return w; }

// Steps range from fine tuning up to the size of the largest value, so an
// early mistake about one piece can still be corrected later.
static W mutate(W w,Rng&r){ int top=64; for(int v:w) top=max(top,abs(v)); int n=1+r.below(3);
  while(n--){ int k=r.below(3)?r.below(NW):r.below(5), size=max(2,top>>r.below(8)), step=1+r.below(size); w[k]+=r.below(2)?step:-step; w[k]=max(-8000,min(8000,w[k])); } return w; }

static void practice(const string&out,int seconds,int threads,int depth,U seed,const string&from){
  Rng r(seed); W best=load(from); vector<W> line{best}; U next=mix(seed)>>8, games=0; auto t0=chrono::steady_clock::now(); int changes=0;
  auto used=[&]{ return int(chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now()-t0).count()); };
  ofstream log(out+"/history.jsonl",ios::app);
  auto fresh=[&](int k){ U s=next; next+=k; return s; };
  for(int round=1;used()<seconds;round++){
    // Finer steps: four times every value plays the same chess.
    int top=0; for(int v:best) top=max(top,abs(v)); if(top&&top<250){ for(int&v:best) v*=4; line.push_back(best); }
    vector<W> c; while(c.size()<64) c.push_back(mutate(best,r));
    vector<Tally> sum(64); vector<int> id(64); for(int i=0;i<64;i++) id[i]=i;
    int plan[3][2]={{64,16},{16,48},{5,160}}; // changes kept, opening pairs each
    for(auto&s:plan){ sort(id.begin(),id.end(),[&](int a,int b){ return sum[a].net()!=sum[b].net()?sum[a].net()>sum[b].net():a<b; }); id.resize(s[0]);
      vector<W> v; for(int i:id) v.push_back(c[i]); auto t=duel(v,{best},depth,s[1],fresh(s[1]),threads); games+=U(s[0])*s[1]*2;
      for(size_t k=0;k<v.size();k++){ Tally&x=sum[id[k]]; x.w+=t[k].w; x.d+=t[k].d; x.l+=t[k].l; } }
    sort(id.begin(),id.end(),[&](int a,int b){ return sum[a].net()>sum[b].net(); });
    // Bring the good changes together: add up the edits of the best 2, 3 and 5
    // survivors. Then the leaders and the blends meet the champion again.
    vector<W> last{c[id[0]],c[id[1]]}; for(int k:{2,3,5}){ W z=best; for(int i=0;i<k;i++) for(int j=0;j<NW;j++) z[j]+=c[id[i]][j]-best[j]; last.push_back(z); }
    auto semi=duel(last,{best},depth,250,fresh(250),threads); games+=U(last.size())*500; int top5=0; for(size_t i=1;i<last.size();i++) if(semi[i].net()>semi[top5].net()) top5=i;
    // The winner must win a new match it was not chosen on, and must also
    // not do worse than the champion against a random earlier champion.
    W cand=last[top5]; Tally t=duel({cand},{best},depth,800,fresh(800),threads)[0]; games+=1600; const W&old=line[r.below(line.size())];
    U s=fresh(200); auto g=duel({cand,best},{old},depth,200,s,threads); games+=800;
    long net=t.net(); bool take=net>0&&net*net>2L*(t.w+t.l)&&g[0].net()>=g[1].net()-20;
    if(take){ best=cand; line.push_back(best); changes++; save(out+"/best.txt",best); save(out+"/champion-"+to_string(changes)+".txt",best); }
    log<<"{\"round\":"<<round<<",\"seconds\":"<<used()<<",\"games\":"<<games<<",\"wins\":"<<t.w<<",\"draws\":"<<t.d<<",\"losses\":"<<t.l<<",\"old\":"<<g[0].net()<<",\"old_best\":"<<g[1].net()<<",\"blend\":"<<(top5>1?"true":"false")<<",\"accepted\":"<<(take?"true":"false")<<",\"values\":["; for(int i=0;i<NW;i++) log<<(i?",":"")<<best[i]; log<<"]}"<<endl;
  } }

static string uci(int m){ if(!m) return "-"; string s; for(int q:{m&63,(m>>6)&63}){ s+=char('a'+(q&7)); s+=char('1'+(q>>3)); } if(m>>12) s+=" pnbrqk"[m>>12]; return s; }
// One request per line: all moves since the start, as integers. The answer is
// the chosen move, its score, the runner-up, its score and the expected line.
// With `think`, every legal move and its score follow after a semicolon.
static void serve(const W&w,int depth,bool think){ string s; while(getline(cin,s)){ if(s=="Q") break; istringstream in(s); Pos p=start(); vector<U> hist{p.key}; U seed=0; int m;
    while(in>>m){ List a; legal(p,a); if(find(a.m,a.m+a.n,m)==a.m+a.n) throw runtime_error("illegal move in request"); p=play(p,m); hist.push_back(p.key); seed=mix(seed^U(m)); }
    Mind x(w); for(size_t i=0;i+1<hist.size();i++) if(count(hist.begin(),hist.end(),hist[i])>=2) x.seen.push_back(hist[i]);
    Rng r(seed); int v=0,m2=0,v2=0; vector<int> line; vector<pair<int,int>> all; m=x.pick(p,depth,r,&v,&line,&m2,&v2,&all);
    cout<<m<<' '<<v<<' '<<m2<<' '<<v2; for(int k:line) cout<<' '<<k; if(think){ cout<<" ;"; for(auto&c:all) cout<<' '<<c.second<<' '<<c.first; } cout<<endl; } }

// What a move does: piece, taken piece, from, to, promotion, check (2 = mate).
static string about(const Pos&p,int m){ int i=m&63,j=(m>>6)&63,t=abs(p.b[i]),x=abs(p.b[j]); if(t==1&&j==p.ep) x=1; Pos q=play(p,m); List a; legal(q,a); int c=inCheck(q)?(a.n?1:2):0;
  ostringstream o; o<<'['<<t<<','<<x<<','<<i<<','<<j<<','<<(m>>12)<<','<<c<<']'; return o.str(); }
static void notes(const W&w,int depth,int games,U seed){ for(int g=0;g<games;g++){ Rng r(mix(seed+g)); Pos p=start(); vector<U> hist; Mind x(w); int open=2+r.below(5),end=0; string out;
    for(int ply=0;ply<240;ply++){ List a; legal(p,a); if(!a.n){ end=inCheck(p)?-p.turn:0; break; } if(p.half>=100||bare(p)||count(hist.begin(),hist.end(),p.key)>=2) break; hist.push_back(p.key);
      if(ply<open){ p=play(p,a.m[r.below(a.n)]); continue; }
      x.seen.clear(); for(size_t i=0;i+1<hist.size();i++) if(count(hist.begin(),hist.end()-1,hist[i])>=2) x.seen.push_back(hist[i]);
      int v=0,m2=0,v2=0; vector<int> line; int m=x.pick(p,depth,r,&v,&line,&m2,&v2); ostringstream o; o<<(out.empty()?"":",")<<"{\"side\":"<<p.turn<<",\"score\":"<<v<<",\"other_score\":"<<v2<<",\"other\":"<<(m2?about(p,m2):"null")<<",\"line\":["; Pos q=p; for(size_t i=0;i<line.size()&&i<3;i++){ o<<(i?",":"")<<about(q,line[i]); q=play(q,line[i]); } o<<"],\"move\":"<<m<<"}"; out+=o.str(); p=play(p,m); }
    cout<<"{\"winner\":"<<end<<",\"plies\":["<<out<<"]}\n"; } }

int main(int argc,char**argv){ init(); vector<string> a(argv+1,argv+argc); if(a.empty()) return 2;
  if(a[0]=="perft"){ Pos p=start(); for(size_t i=2;i<a.size();i++){ List l; legal(p,l); bool hit=false; for(int k=0;k<l.n;k++) if(uci(l.m[k])==a[i]){ p=play(p,l.m[k]); hit=true; break; } if(!hit){ cerr<<"illegal "<<a[i]<<endl; return 1; } if(p.key!=fullKey(p)){ cerr<<"key"<<endl; return 1; } } cout<<perft(p,stoi(a[1]))<<endl; }
  else if(a[0]=="practice"&&a.size()>=6) practice(a[1],stoi(a[2]),stoi(a[3]),stoi(a[4]),stoull(a[5]),a.size()>6?a[6]:"zero");
  else if(a[0]=="serve"||a[0]=="think") serve(load(a[1]),stoi(a[2]),a[0]=="think");
  else if(a[0]=="notes") notes(load(a[1]),stoi(a[2]),stoi(a[3]),stoull(a[4]));
  else if(a[0]=="match"){ Tally t=duel({load(a[1])},{load(a[2])},stoi(a[3]),stoi(a[4])/2,stoull(a[5]),stoi(a[6]))[0]; cout<<t.w<<" wins "<<t.d<<" draws "<<t.l<<" losses"<<endl; }
  else return 2;
  return 0; }
