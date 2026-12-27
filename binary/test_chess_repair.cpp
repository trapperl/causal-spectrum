// Build as a separate translation unit. Run with a fresh scratch directory.
#define CHESS_REPAIR_TEST
#include "chess_repair.cpp"
#include <cassert>
#include <cstring>
#include <iterator>
using namespace std;
static int move_named(const Pos&p,string name){
  List l; legal(p,l);
  for(int j=0;j<l.n;j++) if(uci(l.m[j])==name) return l.m[j];
  throw logic_error("missing legal move "+name);
}
static Pos after(initializer_list<string> moves){
  auto p=start();
  for(auto m:moves){ p=play(p,move_named(p,m)); assert(p.key==fullKey(p)); }
  return p;
}
static vector<int> sizes(const Partition& p){
  map<int,int> c;
  for(int a=0;a<N;a++) if(valid(a)) c[p[a]]++;
  vector<int> v;
  for(auto [_,n]:c) v.push_back(n);
  sort(v.begin(),v.end());
  return v;
}
int main(int argc,char**argv){
  assert(argc==2);
  init();
  auto&r=roles();
  assert(perft(start(),4)==197281);
  auto ep=after({"e2e4","a7a6","e4e5","d7d5","e5d6"});
  assert(ep.b[35]==0 && ep.b[43]==1);
  auto castle=after({"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","e1g1"});
  assert(castle.b[5]==4 && castle.b[6]==6 && !(castle.rights&3));
  auto mate=after({"f2f3","e7e5","g2g4"});
  Model zero; Mind mind(zero); Rng rng(17);
  assert(uci(mind.pick(mate,2,rng))=="d8h4");
  map<pair<int,int>,int> x{{{1,2},6},{{2,3},4}}, y{{{1,2},3},{{2,3},2}};
  assert(primitive(x)==primitive(y));
  y[{1,2}]++; assert(primitive(x)!=primitive(y));
  assert((r.sizes==vector<int>{6,115,150,167,175,178,184}));
  assert(r.size==368 && r.witnesses.size()==178);
  Graph graph=geometry();
  for(int a=0;a<N;a++) if(valid(a)){
    assert(r.coarse[a]==a/64);
    assert(r.fine[a]==r.fine[a^7]);
    assert(addr(1+a/64,a%64)==addr(-(1+a/64),(a%64)^56));
    for(int b=0;b<N;b++) if(valid(b)){
      assert((r.fine[a]==r.fine[b])==(b==a || b==(a^7)));
      for(size_t j=1;j<r.levels.size();j++)
        if(r.levels[j][a]==r.levels[j][b]) assert(r.levels[j-1][a]==r.levels[j-1][b]);
    }
  }
  // A pawn at a3 and one at d3 have the same immediate row yet a later split.
  assert(r.levels[1][16]==r.levels[1][19] && r.fine[16]!=r.fine[19]);
  for(auto t:r.witnesses){
    auto& prev=r.levels[t.round-1];
    assert(prev[t.a]==prev[t.b] && r.levels[t.round][t.a]!=r.levels[t.round][t.b]);
    for(int a:{t.a,t.b}){
      int n=0;
      for(auto e:graph[a][t.contact])
        if(e.dx==t.dx && e.dy==t.dy && prev[e.to]==t.child) n++;
      assert(n==(a==t.a?t.left:t.right));
    }
    assert(t.left*graph[t.b][t.contact].size()!=t.right*graph[t.a][t.contact].size());
  }
  Evidence bank,later;
  assert(fit(bank).table==zero.table);
  auto p=after({"e2e4","d7d5","e4d5"});
  bank.observe(p,1,42);
  int votes=0;
  for(auto s:bank.surplus) votes+=s.w;
  assert(votes==1);
  auto plain=fit(bank,"single");
  auto real=fit(bank);
  assert(real.table[8]>0 && real.table[8]==real.table[48] && real.table!=plain.table);
  assert(plain.order==real.order);
  assert(judge(p,real)<0); // Black to move, one pawn down
  bank=Evidence{};
  later.observe(after({"e2e4"}),1,9);
  bank.update(later);
  assert(bank.chosen()[0]==0); // first observation cannot grade itself
  bank.update(later);
  assert(bank.chosen()[0]>0 && fit(bank).table!=fit(bank,"coarse").table);
  auto [a,b]=groups(bank,"real");
  auto [c,d]=groups(bank,"shuffle");
  assert(sizes(a)==sizes(c) && sizes(b)==sizes(d) && b!=d);
  auto high=Results{1000000000,0,0};
  assert(high.estimate(8192,32)<8192);
  string name=string(argv[1])+"/roundtrip.txt";
  save(name,bank);
  auto copy=load(name);
  assert(copy.quality==bank.quality);
  for(auto mode:{"real","coarse","single","shuffle","mirror"})
    assert(fit(copy,mode).table==fit(bank,mode).table);
  ofstream(name,ios::app)<<"bad";
  bool caught=false;
  try {load(name);} catch(const runtime_error&){caught=true;}
  assert(caught);
  // The exact same observations must reach the same address with any thread count.
  Evidence one,many;
  batch(real,real,1,12,9400,1,&one);
  batch(real,real,1,12,9400,3,&many);
  save(name,one); save(name+"2",many);
  ifstream f(name),g(name+"2");
  assert(string(istreambuf_iterator<char>(f),{})==string(istreambuf_iterator<char>(g),{}));
  cout<<"Passed rules, weighted equivalence, witnesses, role transfer, future-only "
        "selection, matched controls, persistence and parallel replay.\n";
}
