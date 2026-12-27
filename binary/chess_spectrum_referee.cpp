// Integer referee. The rules from binary/chess_practice.cpp at 077e2c5
// are reproduced below with extra pseudo-legal list space. No evaluator,
// move ordering, weights, search, self-play or training logic is imported.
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
struct List{ int m[512]; int n=0; void add(int x){ m[n++]=x; } };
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


// A line contains only the already played moves. The trial moves and
// materialized legal reply menus are independent of the next human move.
static void inspect(const string& line) {
    istringstream history(line);
    Pos p = start();
    int chosen;
    while (history >> chosen) {
        List moves;
        legal(p, moves);
        if (find(moves.m, moves.m + moves.n, chosen) == moves.m + moves.n) {
            cout << "illegal\n";
            return;
        }
        p = play(p, chosen);
    }
    List moves;
    legal(p, moves);
    cout << p.key << ' ' << p.half << ' ' << inCheck(p) << ' ' << bare(p);
    for (int i = 0; i < moves.n; ++i) {
        const int m = moves.m[i], from = m & 63, to = (m >> 6) & 63;
        const Pos after = play(p, m);
        int lost = abs(p.b[to]);
        if (to == p.ep && abs(p.b[from]) == 1) lost = 1;
        List reply;
        legal(after, reply);
        int recapture = 0;
        for (int r = 0; r < reply.n; ++r) {
            const int move = reply.m[r], dest = (move >> 6) & 63;
            int taken = dest;
            if (dest == after.ep && abs(after.b[move & 63]) == 1)
                taken -= 8 * after.turn;
            if (taken == to) recapture |= 1 << abs(after.b[move & 63]);
        }
        cout << ' ' << m << ' ' << abs(p.b[from]) << ' ' << lost
             << ' ' << abs(after.b[to]) << ' ' << inCheck(after)
             << ' ' << recapture << ' ' << (reply.n != 0);
    }
    cout << '\n';
}

int main(int argc, char **argv) {
    init();
    if (argc == 2 && string(argv[1]) == "perft") {
        cout << perft(start(), 4) << '\n';
        return 0;
    }
    string line;
    while (getline(cin, line)) inspect(line);
}

