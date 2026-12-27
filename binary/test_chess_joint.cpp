// Unit and integration checks. No Stockfish or private files are needed.
#define CHESS_JOINT_TEST
#include "chess_joint.cpp"
#include <cassert>
using namespace joint;

static int packed(const Pos&p,const string&name){
  List l; legal(p,l);
  for(int i=0;i<l.n;i++) if(uci(l.m[i])==name) return l.m[i];
  throw logic_error("test move unavailable");
}
static Pos after(initializer_list<string> line){
  Pos p=start();
  for(auto&m:line) p=play(p,packed(p,m));
  return p;
}
static Bank parity(U offset,bool flip=false,int n=SUPPORT){
  Bank b;
  for(int k=0;k<2*n;k++){
    Fork f; f.id=offset+k;
    int win=k%2;
    f.arm[win].facts=(k/2)%2?flag(SPACE)|flag(TO_DEFENCE):0;
    f.arm[1-win].facts=(k/2)%2?flag(SPACE):flag(TO_DEFENCE);
    f.y=(win?-1:1)*(flip?-1:1);
    b.push_back(f);
  }
  return b;
}
static Bank coincide(U offset){
  Bank b;
  for(int k=0;k<SUPPORT;k++){
    Fork f; f.id=offset+2*k;
    int win=k%2;
    f.arm[win].reply(flag(LOSES)|flag(CHECK_BACK));
    f.arm[1-win].reply(flag(LOSES));
    f.arm[1-win].reply(flag(CHECK_BACK));
    f.y=win?-1:1; b.push_back(f);
    f=Fork{}; f.id=offset+2*k+1;
    f.arm[0].reply(flag(LOSES));
    f.arm[1].reply(flag(CHECK_BACK)); b.push_back(f);
    f=Fork{}; f.id=offset+2*SUPPORT+k; b.push_back(f);
  }
  return b;
}
static string response(const Player&player,Mode mode,const string&prefix,bool measure=false){
  istringstream inputs(prefix+"\nQ\n"); ostringstream result;
  auto*oldIn=cin.rdbuf(inputs.rdbuf()); auto*oldOut=cout.rdbuf(result.rdbuf());
  respond(player,mode,2,false,measure);
  cin.rdbuf(oldIn); cout.rdbuf(oldOut);
  return result.str();
}
int main(int argc,char**argv){
  assert(argc==2);
  init();
  Model frozen; frozen.order[1]=ARCHIVED_PAWN;
  assert(perft(start(),4)==197281);
  // Two factual marginals say nothing about whether events shared a reply.
  Signs same,apart;
  same.reply(flag(LOSES)|flag(CHECK_BACK));
  apart.reply(flag(LOSES)); apart.reply(flag(CHECK_BACK));
  assert(same.facts==apart.facts && same.together!=apart.together);
  // After a double pawn move, en passant takes the mover on another square.
  auto p=after({"a2a3","e7e5","a3a4","e5e4"});
  auto m=packed(p,"d2d4");
  auto q=play(p,m);
  assert(captured(q,packed(q,"e4d3"))==target(m));
  Signs s=observeMove(p,m,frozen),now=observeMove(p,m,frozen,false);
  assert(s.has(LOSES_MOVER) && !now.has(LOSES_MOVER));
  assert((s.facts&(flag(LATE)-1))==now.facts && now.together==0);
  auto castle=after({"e2e4","e7e5","g1f3","b8c6","f1c4","g8f6"});
  assert(observeMove(castle,packed(castle,"e1g1"),frozen).has(SHELTER));
  auto mate=after({"f2f3","e7e5","g2g4"});
  Rng tie(2); Mind mind(frozen);
  Choice c=top(mind,mate,2,tie,true);
  assert(uci(c.first)=="d8h4" && margin(c,frozen)<0);
  c={1,2,585,0,{}};
  assert(margin(c,frozen)==BINS-1);
  c.v++; assert(margin(c,frozen)<0);
  bool limit=true;
  assert(outcome(start(),{start().key},frozen,1,2,0,limit)==0 && limit);
  auto end=play(mate,packed(mate,"d8h4"));
  assert(outcome(end,{end.key},frozen,1,2,0,limit)==-1 && !limit);
  // Equal marginals, an empirically supported nonadditive target, and a
  // counterexample on confirmation which must veto the same interaction.
  Trace t,u,v;
  auto training=parity(1),confirmation=parity(1000);
  Policy a=discover(training,confirmation,F,t);
  assert(a.terms.size()==1 && a.terms[0].kind==PRODUCT);
  for(auto&f:confirmation){
    assert(a.predict(f)==8*Q*f.y);
    assert(a.predict(f,true)==0);
  }
  assert(discover(training,parity(2000,true),F,u).terms.empty());
  assert(discover(training,parity(3000,false,SUPPORT-2),F,v).terms.empty());
  Trace w,x;
  auto A=coincide(1),B=coincide(3000);
  auto jointModel=discover(A,B,F,w);
  assert(jointModel.terms.size()==1 && jointModel.terms[0].kind==TOGETHER);
  assert(discover(A,B,LATE,x).terms.empty());
  assert(jointModel.predict(B[0])>0 && !jointModel.predict(B[0],true));
  assert(jointModel.predict(B[3])<0);
  Fork unseen=B[3]; unseen.bin=5;
  assert(!jointModel.predict(unseen));
  // Repeated games or positions never supply extra validation evidence.
  Data d; Fork one{}; one.position=91; one.opening=81;
  d.add(one); one.opening=82; d.add(one); one.opening=81; one.position=92; d.add(one);
  assert(d.duplicates==2 && d.fit.size()+d.confirm.size()+d.test.size()==1);
  Player player{frozen,jointModel,a};
  string file=string(argv[1])+"/saved.txt";
  writeModel(file,player);
  auto loaded=readModel(file);
  for(Mode mode:{FULL,SINGLE,IMMEDIATE,BASE})
    for(auto&f:B) assert(loaded.prediction(f,mode)==player.prediction(f,mode));
  ofstream(file,ios::app)<<"bad";
  bool caught=false;
  try {readModel(file);} catch(const runtime_error&){caught=true;}
  assert(caught);
  // Force an observed difference through the actual live search interface.
  // Check the reported alternative's whole PV and the untouched base.
  tie=Rng(0); mind.seen.clear();
  c=top(mind,start(),2,tie,true);
  auto left=observeMove(start(),c.first,frozen);
  auto right=observeMove(start(),c.second,frozen);
  assert(left.facts!=right.facts);
  int i=__builtin_ctzll(left.facts^right.facts);
  player.full=Policy{}; player.full.lead[0]=0;
  player.full.terms.push_back({BIT,i,-1,left.has(i)?-Q:Q});
  auto changed=response(player,FULL,"",true);
  assert(changed.find(" ;1 1 1")!=string::npos);
  auto unchanged=response(player,BASE,"",true);
  assert(unchanged.find(" ;1 0 0")!=string::npos);
  istringstream moves(changed); int selected,score,other,worse,move;
  moves>>selected>>score>>other>>worse;
  assert(selected==c.second && other==c.first && score==c.w && worse==c.v);
  p=start(); int count=0;
  while(moves>>move){ assert(packed(p,uci(move))==move);p=play(p,move);count++; }
  assert(count==2);
  cout<<"Passed search, legal reply, en passant, terminal, matched product, support, "
        "split, joint outcome, persistence and decision checks.\n";
}
