// 155. Keep the complete 154 player as a frozen search and rollout policy.
// The only new choice is whether to take its runner-up in a close position.
#define CHESS_REPAIR_TEST
#include "chess_repair.cpp"

namespace joint {
constexpr int Q=4096, SUPPORT=32, BINS=6, MAX_FORKS=2000000;
constexpr int ARCHIVED_PAWN=585; // 154, seed 22, accepted round 304
using I=int64_t;

// Supplied event language. A bit means "possible" for a reply effect.
// No bit names a recommended action, outcome or piece value.
enum Fact {
  PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, TAKE, CHECK, ADVANCE, SHELTER,
  FROM_ATTACK, FROM_DEFENCE, TO_ATTACK, TO_DEFENCE, CONTACT, BRANCH,
  SUPPORTS, NEAR_KING, FREES, SPACE, CHECKED, FEW, LEAD, PAWN_GUARD,
  LATE,
  LOSES=LATE, LOSES_MOVER, CHECK_BACK, REPLY_EXPOSED, REPLY_PROTECTED,
  CHASED, THREAT, ENDS_NEAR, FORWARD_REPLY, PAWN_REPLY, F
};
const char* const name[]={
  "pawn","knight","bishop","rook","queen","king","capture","check","forward","castle",
  "origin_attacked","origin_guarded","destination_attacked","destination_guarded",
  "attacks_enemy","attacks_several","guards_friend","near_enemy_king","frees_slider",
  "reach_up","in_check","sparse","ahead","pawn_cover",
  "reply_captures","reply_takes_mover","reply_checks","reply_exposed","reply_guarded",
  "reply_threatens_mover","reply_attacks_other","reply_near_king","reply_advances","reply_pawn"
};
static_assert(size(name)==F && F<=64 && (F-LATE)*(F-LATE-1)/2<=64);

inline U flag(int i){ return U(1)<<i; }
inline U jointFlag(int i,int j){ // LATE <= i < j < F
  int k=j-LATE;
  return flag(k*(k-1)/2+i-LATE);
}
struct Signs {
  U facts=0, together=0;
  void set(int i,bool yes){ if(yes) facts|=flag(i); }
  int has(int i)const{ return (facts>>i)&1; }
  void reply(U event){
    // Existential projections of ONE joint outcome. Never form a conjunction
    // from different replies. Multiplicity is irrelevant for this set query.
    facts|=event;
    for(int j=LATE+1;j<F;j++) if(event&flag(j))
      for(int i=LATE;i<j;i++) if(event&flag(i)) together|=jointFlag(i,j);
  }
};
static int distance(int a,int b){ return max(abs(a%8-b%8),abs(a/8-b/8)); }
static int target(int m){ return (m>>6)&63; }
static int captured(const Pos&p,int move){
  int i=move&63,j=target(move);
  if(p.b[j]) return j;
  if(abs(p.b[i])==1 && j==p.ep) return j-8*p.turn;
  return -1;
}
// Mask of squares contacted, including the first blocker on each ray.
// Geometric attacks can include pinned pieces. Move trials always use legal().
static U contacts(const Pos&p,int i){
  U z=0; int t=abs(p.b[i]);
  if(!t) return 0;
  if(t==1){
    int j=i+(p.b[i]>0?8:-8);
    if(i%8) z|=flag(j-1);
    if(i%8<7) z|=flag(j+1);
  }else if(t==2||t==6){
    for(int j:(t==2?KN[i]:KG[i])) z|=flag(j);
  }else for(int k=t==3?4:0;k<(t==4?4:8);k++)
    for(int j:RAY[i][k]){ z|=flag(j); if(p.b[j]) break; }
  return z;
}

static Signs observeMove(const Pos&p,int move,const Model&base,bool delayed=true){
  int s=p.turn,i=move&63,j=target(move),t=abs(p.b[i]);
  Pos q=play(p,move);
  Signs a;
  a.set(roles().coarse[addr(p.b[i],i)],true);
  a.set(TAKE,captured(p,move)>=0);
  a.set(CHECK,inCheck(q));
  a.set(ADVANCE,s*(j/8-i/8)>0);
  a.set(SHELTER,t==6 && abs(i-j)==2);
  a.set(FROM_ATTACK,attacked(p.b,i,-s));
  a.set(FROM_DEFENCE,attacked(p.b,i,s));
  a.set(TO_ATTACK,attacked(q.b,j,-s));
  a.set(TO_DEFENCE,attacked(q.b,j,s));
  U mine=0,enemies=0;
  int before=0,after=0;
  for(int k=0;k<64;k++){
    if(q.b[k]*s>0) mine|=flag(k);
    if(q.b[k]*s<0) enemies|=flag(k);
    if(p.b[k]*s>0) before+=__builtin_popcountll(contacts(p,k));
    if(q.b[k]*s>0) after+=__builtin_popcountll(contacts(q,k));
    if(p.b[k]*s>=3 && p.b[k]*s<=5 && q.b[k]==p.b[k])
      a.set(FREES,(contacts(q,k)&~contacts(p,k))!=0);
    if(q.b[k]==s && (contacts(q,k)&flag(j))) a.set(PAWN_GUARD,true);
  }
  U reach=contacts(q,j);
  a.set(CONTACT,reach&enemies);
  a.set(BRANCH,__builtin_popcountll(reach&enemies)>1);
  a.set(SUPPORTS,reach&mine);
  a.set(NEAR_KING,distance(j,q.king(-s))<=2);
  a.set(SPACE,after>before);
  a.set(CHECKED,inCheck(p));
  a.set(FEW,__builtin_popcountll(mine|enemies)<=16);
  a.set(LEAD,judge(p,base)>0);
  if(!delayed) return a;
  List replies; legal(q,replies);
  for(int k=0;k<replies.n;k++){
    int m=replies.m[k],u=m&63,v=target(m),removed=captured(q,m);
    Pos r=play(q,m);
    U hit=contacts(r,v),event=0;
    auto bit=[&](int b,bool yes){ if(yes) event|=flag(b); };
    bit(LOSES,removed>=0);
    bit(LOSES_MOVER,removed==j);
    bit(CHECK_BACK,inCheck(r));
    bit(REPLY_EXPOSED,attacked(r.b,v,s));
    bit(REPLY_PROTECTED,attacked(r.b,v,-s));
    bit(CHASED,removed!=j && (hit&flag(j)));
    bit(THREAT,hit & mine & ~flag(j) & ~flag(q.king(s)) &
               ~(removed<0?U(0):flag(removed)));
    bit(ENDS_NEAR,distance(v,r.king(s))<=2);
    bit(FORWARD_REPLY,s*(v/8-u/8)<0);
    bit(PAWN_REPLY,abs(q.b[u])==1);
    a.reply(event);
  }
  return a;
}

struct Choice {
  int first=0,second=0,v=0,w=0;
  vector<int> line;
};
static Choice top(Mind& brain,const Pos&p,int depth,Rng&tie,bool pv){
  Choice c;
  // Asking for second guarantees full search windows for EVERY root move.
  c.first=brain.pick(p,depth,tie,&c.v,pv?&c.line:nullptr,&c.second,&c.w);
  return c;
}
static int margin(const Choice&c,const Model&base){
  int unit=max(1,base.order[1]);
  if(!c.first||!c.second||abs(c.v)>=MATE/2||abs(c.w)>=MATE/2) return -1;
  int gap=c.v-c.w;
  if(gap<0||gap>unit) return -1;
  if(!gap) return 0;
  for(int k=1;k<BINS;k++) if(gap*(1<<(BINS-1-k))<=unit) return k;
  return -1;
}
static bool finished(const Pos&p,const vector<U>&history,int&result){
  result=0;
  List l; legal(p,l);
  if(!l.n){ if(inCheck(p)) result=-p.turn; return true; }
  return p.half>=100 || bare(p) || count(history.begin(),history.end(),p.key)>=3;
}
static void remember(Mind&mind,const vector<U>&history){
  mind.seen.clear();
  for(size_t i=0;i+1<history.size();i++)
    if(count(history.begin(),history.end(),history[i])>=2) mind.seen.push_back(history[i]);
}
static bool canCompare(const Pos&p,const Choice&c,const vector<U>&h,const Model&base){
  if(margin(c,base)<0) return false;
  for(int m:{c.first,c.second}){
    Pos q=play(p,m); int result;
    if(finished(q,h,result)||count(h.begin(),h.end(),q.key)>=2) return false;
  }
  return true;
}

struct Fork {
  Signs arm[2];
  int bin=0,y=0; // mover's result after first minus result after second
  U id=0,opening=0,position=0;
  int8_t result[2]={};
  bool cutoff[2]={};
};
static int outcome(Pos p,vector<U> h,const Model&model,U random,int depth,int remaining,bool&cutoff){
  cutoff=false;
  Rng tie(random);
  Mind brain(model);
  for(int t=0;t<remaining;t++){
    int result;
    if(finished(p,h,result)) return result;
    remember(brain,h);
    p=play(p,brain.pick(p,depth,tie));
    h.push_back(p.key);
  }
  int result;
  if(finished(p,h,result)) return result;
  cutoff=true;
  return 0;
}
static bool generate(Fork&f,const Model&base,U seed,U id,int depth){
  U key=mix(seed+id);
  Pos p=start(); vector<U> h{p.key}; U historySeed=0;
  Rng opening(key),tie(mix(key+1));
  int length=6+int(key%5);
  for(int k=0;k<length;k++){
    List moves; legal(p,moves); if(!moves.n) return false;
    int m=moves.m[opening.below(moves.n)];
    historySeed=mix(historySeed^U(m));
    p=play(p,m); h.push_back(p.key);
  }
  if(inCheck(p)) return false;
  f.opening=p.key; f.id=id;
  int probe=opening.below(48);
  Mind brain(base);
  for(int k=0;k<=probe;k++){
    int result;
    if(finished(p,h,result)) return false;
    remember(brain,h);
    if(k<probe){
      int m=brain.pick(p,depth,tie);
      historySeed=mix(historySeed^U(m));
      p=play(p,m); h.push_back(p.key);
      continue;
    }
    Rng choose(historySeed);
    Choice c=top(brain,p,4,choose,false);
    if(!canCompare(p,c,h,base)) return false;
    f.position=p.key; f.bin=margin(c,base);
    // Only the prefix and legal simulations enter the observation.
    f.arm[0]=observeMove(p,c.first,base);
    f.arm[1]=observeMove(p,c.second,base);
    for(int z:{0,1}){
      Pos q=play(p,z?c.second:c.first);
      h.push_back(q.key);
      f.result[z]=p.turn*outcome(q,h,base,mix(key+2),depth,239-k,f.cutoff[z]);
      h.pop_back();
    }
    f.y=f.result[0]-f.result[1];
    return true;
  }
  return false;
}

// Binary questions, their centered product, and whether two response
// facts are possible in ONE reply or only in different replies.
enum Kind { BIT, PRODUCT, TOGETHER };
struct Term {
  int kind,i,j,value;
  int sign(const Signs&s)const{
    if(kind==BIT) return s.has(i);
    if(kind==PRODUCT) return (s.has(i)==s.has(j))?1:-1;
    if(!s.has(i)||!s.has(j)) return 0;
    return (s.together&jointFlag(i,j))?1:-1;
  }
  int diff(const Fork&f)const{ return sign(f.arm[0])-sign(f.arm[1]); }
};
struct Cell {
  I sum=0;
  int n=0,distinct=0;
  U witness=0;
  void add(int y,U id,bool unique){
    sum+=y;
    n++;
    if(unique){ if(!distinct) witness=id; distinct++; }
  }
  int mean()const{ return n?int(sum*Q/n):0; }
};
struct Table {
  array<Cell,5> m{};
  void add(const Fork&f,int i,int j){
    int prev=-1;
    for(int z:{0,1}){
      const Signs&s=f.arm[z];
      int cell=s.has(i);
      if(j>=0){
        cell=2*cell+s.has(j);
        if(cell==3 && i>=LATE && (s.together&jointFlag(i,j))) cell=4;
      }
      m[cell].add(z?-f.y:f.y,f.id,prev!=cell);
      prev=cell;
    }
  }
};
static int sgn(I x){ return (x>0)-(x<0); }
static Cell pooled(Cell a,const Cell& b){
  a.sum+=b.sum; a.n+=b.n;
  // Distinct cannot be added when the alternative is in the other
  // subcell. max is a conservative lower bound, sufficient for gating.
  a.distinct=max(a.distinct,b.distinct);
  if(!a.witness) a.witness=b.witness;
  return a;
}
struct Contrast {
  array<Cell,5> m;
  int n,coefficient=0,direction=0;
  bool supported=true;
  explicit Contrast(const Table&t,int kind):m(t.m),n(kind==BIT?2:kind==PRODUCT?4:5){
    if(kind==PRODUCT) m[3]=pooled(m[3],m[4]);
    for(int k=0;k<n;k++) if(m[k].distinct<SUPPORT) supported=false;
    if(!supported) return;
    // Predict 8 times the signed fork difference in Q units. Compare
    // conditional proportions before any truncation of the coefficient.
    if(kind==BIT||kind==TOGETHER){
      int b=kind==BIT?1:4,a=b-1;
      I x=m[b].sum*m[a].n-m[a].sum*m[b].n;
      coefficient=int(x*Q*(kind==BIT?4:2)/(I(m[a].n)*m[b].n));
      direction=sgn(x);
    }else{
      // Four-cell mixed difference. Any sum of two unary functions
      // has zero contrast. Bound below 16*(2*MAX_FORKS)^4 fits int128.
      __int128 den=1,num=0;
      for(int k=0;k<4;k++) den*=m[k].n;
      for(int k=0;k<4;k++) num+=(k==0||k==3?1:-1)*m[k].sum*(den/m[k].n);
      coefficient=int(num*Q/den);
      direction=(num>0)-(num<0);
    }
  }
};

using Bank=vector<Fork>;
struct Policy {
  array<int,BINS> lead{};
  vector<Term> terms;
  Policy(){ lead.fill(-1); }
  int predict(const Fork&f,bool additive=false)const{
    if(lead[f.bin]<0) return 0;
    int v=lead[f.bin];
    for(auto&t:terms) if(!additive || t.kind==BIT) v+=t.diff(f)*t.value;
    return v;
  }
};
struct Candidate {
  Term term;
  Contrast fit,confirm;
  I gain=0;
};
struct Trace {
  int tried=0,supported=0,consistent=0,improved=0;
  vector<Candidate> accepted;
};
static I square(I v){ return v*v; }
static int clampPrediction(int v){return clamp(v,-16*Q,16*Q);}
// Scores two complete, fixed predictions on distinct confirmation forks.
// Integer comparison selects or rejects each term. It never adjusts a value.
static I gain(const Term&t,const Bank&check,const vector<int>&current){
  I delta=0;
  for(size_t i=0;i<check.size();i++){
    int change=t.diff(check[i])*t.value;
    if(!change) continue;
    I answer=8*Q*check[i].y;
    delta+=square(answer-clampPrediction(current[i]))
          -square(answer-clampPrediction(current[i]+change));
  }
  return delta;
}
static Policy discover(const Bank&train,const Bank&check,int width,Trace&trace){
  Policy p;
  array<Cell,BINS> bins{};
  for(const auto&f:train) bins[f.bin].add(f.y,f.id,true);
  for(int k=0;k<BINS;k++) if(bins[k].n>=SUPPORT)
    p.lead[k]=max(0,8*bins[k].mean());
  Bank valid;
  for(const auto&f:check) if(p.lead[f.bin]>=0) valid.push_back(f);
  vector<int> current;
  for(auto&f:valid) current.push_back(p.lead[f.bin]);
  for(int phase:{0,1}){
    vector<Candidate> pool;
    auto propose=[&](int i,int j,int kind,const Table&left,const Table&right){
      trace.tried++;
      Contrast a(left,kind),b(right,kind);
      if(!a.supported||!b.supported) return;
      trace.supported++;
      if(!a.coefficient || a.direction!=b.direction) return;
      trace.consistent++;
      Term t{kind,i,j,a.coefficient};
      I d=gain(t,valid,current);
      if(d<=0) return;
      trace.improved++;
      pool.push_back({t,a,b,d});
    };
    for(int i=0;i<width;i++) for(int j=phase?i+1:-1;j<(phase?width:0);j++){
      Table a,b;
      for(const auto&f:train) a.add(f,i,j);
      for(const auto&f:valid) b.add(f,i,j);
      propose(i,j,phase?PRODUCT:BIT,a,b);
      if(phase && i>=LATE) propose(i,j,TOGETHER,a,b);
    }
    stable_sort(pool.begin(),pool.end(),[](const auto&a,const auto&b){return a.gain>b.gain;});
    U used=0;
    for(auto&candidate:pool){
      auto t=candidate.term;
      U mask=flag(t.i)|(phase?flag(t.j):0);
      if(used&mask) continue; // no fact participates in two products
      candidate.gain=gain(t,valid,current);
      if(candidate.gain<=0) continue;
      for(size_t k=0;k<valid.size();k++) current[k]+=t.diff(valid[k])*t.value;
      trace.accepted.push_back(candidate);
      p.terms.push_back(t);
      used|=mask;
    }
  }
  return p;
}
enum Mode { FULL, SINGLE, IMMEDIATE, BASE };
const char* const modes[]={"full","single","immediate","base"};
static Mode parseMode(const string&s){
  for(int m=0;m<4;m++) if(s==modes[m]) return Mode(m);
  throw invalid_argument("unknown arm");
}
struct Player {
  Model frozen;
  Policy full,immediate;
  int prediction(const Fork&f,Mode arm)const{
    if(arm==BASE) return 0;
    if(arm==IMMEDIATE) return immediate.predict(f);
    return full.predict(f,arm==SINGLE);
  }
};

// A self-contained private checkpoint. Retain the exact frozen 154 tables
// and search ordering, not a path that can later refer to a different player.
static void writeModel(const string&file,const Player&player){
  ofstream out;
  out.exceptions(ios::failbit|ios::badbit);
  out.open(file+".tmp");
  out<<"chess-joint-155-v1\n";
  for(int x:player.frozen.table) out<<x<<' ';
  out<<'\n';
  for(int x:player.frozen.order) out<<x<<' ';
  out<<'\n';
  for(auto p:{&player.full,&player.immediate}){
    for(int v:p->lead) out<<v<<' ';
    out<<'\n'<<p->terms.size()<<'\n';
    for(auto t:p->terms) out<<t.kind<<' '<<t.i<<' '<<t.j<<' '<<t.value<<'\n';
  }
  out.close(); filesystem::rename(file+".tmp",file);
}
static Player readModel(const string&file){
  ifstream in(file); string tag;
  if(!(in>>tag)||tag!="chess-joint-155-v1") throw runtime_error("wrong model type");
  auto read=[&](int low,int high){
    int v;
    if(!(in>>v)||v<low||v>high) throw runtime_error("invalid model field");
    return v;
  };
  Player x;
  for(int&v:x.frozen.table) v=read(-10240,10240);
  for(int&v:x.frozen.order) v=read(-8192,8192);
  for(auto p:{&x.full,&x.immediate}){
    int width=p==&x.full?int(F):int(LATE);
    for(int&v:p->lead) v=read(-1,16*Q);
    U singles=0,pairs=0;
    int n=read(0,width+width/2);
    while(n--){
      Term t{read(BIT,TOGETHER),read(0,width-1),read(-1,width-1),read(-16*Q,16*Q)};
      if(t.kind==BIT){
        if(t.j!=-1 || (singles&flag(t.i))) throw runtime_error("bad unary term");
        singles|=flag(t.i);
      }else{
        if(t.j<=t.i || (t.kind==TOGETHER && t.i<LATE) || pairs&(flag(t.i)|flag(t.j)))
          throw runtime_error("bad joint term");
        pairs|=flag(t.i)|flag(t.j);
      }
      p->terms.push_back(t);
    }
  }
  if(in>>tag) throw runtime_error("trailing data");
  return x;
}
static string describe(const Term&t){
  string s=name[t.i];
  if(t.kind!=BIT) s+=string(t.kind==PRODUCT?" * ":" same_reply ")+name[t.j];
  return s;
}
static void respond(const Player&player,Mode arm,int depth,bool explain,bool measure=false){
  const Model&base=player.frozen;
  string line;
  while(getline(cin,line)){
    if(line=="Q") break;
    istringstream in(line);
    Pos p=start();
    vector<U> history{p.key}; U seed=0;
    while(in>>ws && !in.eof()){
      int m;
      if(!(in>>m)) throw runtime_error("invalid input");
      List l; legal(p,l);
      if(find(l.m,l.m+l.n,m)==l.m+l.n) throw runtime_error("illegal move");
      p=play(p,m); history.push_back(p.key); seed=mix(seed^U(m));
    }
    Mind mind(base); remember(mind,history);
    Rng tie(seed);
    Choice c=top(mind,p,depth,tie,true);
    bool eligible=canCompare(p,c,history,base);
    Fork f; bool swapChoice=false,matched=false;
    if(eligible && arm!=BASE){
      f.bin=margin(c,base);
      f.arm[0]=observeMove(p,c.first,base,arm!=IMMEDIATE);
      f.arm[1]=observeMove(p,c.second,base,arm!=IMMEDIATE);
      const Policy&pol=arm==IMMEDIATE?player.immediate:player.full;
      if(pol.lead[f.bin]>=0) for(auto&t:pol.terms)
        if((arm!=SINGLE || t.kind==BIT) && t.diff(f)) matched=true;
      swapChoice=player.prediction(f,arm)<0;
      if(swapChoice&&!matched) throw logic_error("unsupported switch");
    }
    if(explain){
      cout<<"{\"base\":\""<<uci(c.first)<<"\",\"alternative\":\""<<uci(c.second)
          <<"\",\"eligible\":"<<eligible<<",\"switched\":"<<swapChoice<<",\"active\":[";
      bool comma=false;
      if(matched){
        const Policy&pol=arm==IMMEDIATE?player.immediate:player.full;
        if(pol.lead[f.bin]>=0) for(auto&t:pol.terms){
          if(arm==SINGLE && t.kind!=BIT) continue;
          int effect=t.diff(f)*t.value;
          if(!effect) continue;
          cout<<(comma?",":"")<<"{\"term\":\""<<describe(t)<<"\",\"favors\":\""
              <<uci(effect>0?c.first:c.second)<<"\"}";
          comma=true;
        }
      }
      cout<<"]}"<<endl;
      continue;
    }
    if(swapChoice){
      swap(c.first,c.second); swap(c.v,c.w);
      // Reproduce the selected root branch with the original search.
      mind.seen.push_back(p.key);
      int value=-mind.look(play(p,c.first),depth-1,-INF,INF,1,&c.line);
      if(value!=c.v) throw logic_error("inconsistent alternative score");
      c.line.insert(c.line.begin(),c.first);
    }
    // The numbers remain the original search scores, even after a switch.
    cout<<c.first<<' '<<c.v<<' '<<c.second<<' '<<c.w;
    for(int m:c.line) cout<<' '<<m;
    if(measure) cout<<" ;"<<eligible<<' '<<matched<<' '<<swapChoice;
    cout<<endl;
  }
}

static void writeTrace(ostream&out,const Trace&t){
  int product=0,joint=0,delayed=0;
  for(auto&c:t.accepted){
    product+=c.term.kind==PRODUCT; joint+=c.term.kind==TOGETHER;
    delayed+=max(c.term.i,c.term.j)>=LATE;
  }
  out<<"{\"tried\":"<<t.tried<<",\"supported\":"<<t.supported
     <<",\"consistent\":"<<t.consistent<<",\"improved\":"<<t.improved
     <<",\"selected\":"<<t.accepted.size()<<",\"products\":"<<product
     <<",\"same_reply\":"<<joint<<",\"using_replies\":"<<delayed<<",\"terms\":[";
  bool comma=false;
  for(auto&c:t.accepted){
    out<<(comma?",":"")<<"{\"name\":\""<<describe(c.term)<<"\"";
    comma=true;
    if(c.term.kind!=BIT){
      // IDs regenerate the exact self-play forks with this frozen base.
      for(int q:{0,1}){
        auto&proof=q?c.confirm:c.fit;
        out<<",\""<<(q?"confirm":"fit")<<"\":{\"direction\":"<<proof.direction
           <<",\"min_support\":[";
        for(int k=0;k<proof.n;k++) out<<(k?",":"")<<proof.m[k].distinct;
        out<<"],\"fork_ids\":[";
        for(int k=0;k<proof.n;k++) out<<(k?",":"")<<proof.m[k].witness;
        out<<"]}";
      }
    }
    out<<"}";
  }
  out<<"]}";
}
static void heldOut(ostream&out,const Bank&bank,const Player&player){
  out<<"{";
  for(Mode m:{FULL,SINGLE,IMMEDIATE,BASE}){
    I loss=0; int wins=0,misses=0,swaps=0,gained=0,different=0;
    for(auto&f:bank){
      int v=player.prediction(f,m);
      bool swapChoice=v<0;
      different+=swapChoice!=(player.prediction(f,FULL)<0);
      swaps+=swapChoice;
      gained-=swapChoice?f.y:0;
      int result=swapChoice?-f.y:f.y;
      wins+=result>0; misses+=result<0;
      // 154 has a choice but no prediction in fork outcome units.
      loss+=square(8*Q*f.y-clampPrediction(v));
    }
    out<<(m==FULL?"":",")<<'"'<<modes[m]<<"\":{\"better\":"<<wins
       <<",\"worse\":"<<misses<<",\"ties\":"<<bank.size()-wins-misses
       <<",\"switches\":"<<swaps<<",\"gain_x2\":"<<gained
       <<",\"different_from_full\":"<<different;
    if(m!=BASE) out<<",\"squared_error\":"<<loss;
    out<<"}";
  }
  out<<"}";
}
struct Data {
  Bank fit,confirm,test;
  set<U> openings,positions; // no floating load-factor arithmetic
  int duplicates=0,skips=0,cutoffs=0,draws=0;
  void add(const Fork&f){
    if(openings.count(f.opening)||positions.count(f.position)){duplicates++;return;}
    openings.insert(f.opening); positions.insert(f.position);
    for(int z:{0,1}){
      cutoffs+=f.cutoff[z];
      draws+=!f.cutoff[z] && !f.result[z];
    }
    int split=mix(f.opening^155)%10;
    (split<5?fit:split<8?confirm:test).push_back(f);
  }
};
static void collect(Data&data,const Model&base,U seed,int depth,int threads,int n,U first){
  vector<Fork> rows(n);
  vector<uint8_t> valid(n);
  atomic<int> next{0};
  auto work=[&]{
    for(int i;(i=next++)<n;) valid[i]=generate(rows[i],base,seed,i+first,depth);
  };
  vector<thread> pool;
  for(int i=0;i<threads;i++) pool.emplace_back(work);
  for(auto&t:pool) t.join();
  for(int i=0;i<n;i++) if(valid[i]) data.add(rows[i]); else data.skips++;
}
static void learn(const string&folder,const string&basefile,int seconds,int threads,int depth,U seed){
  if(!filesystem::is_directory(folder)||!filesystem::is_empty(folder))
    throw runtime_error("need fresh empty output directory");
  Player player;
  player.frozen=fit(load(basefile));
  if((seed==15522||seed==19055) && player.frozen.order[1]!=ARCHIVED_PAWN)
    throw runtime_error("wrong 154 pawn value");
  Data data;
  ofstream log;
  log.exceptions(ios::failbit|ios::badbit); log.open(folder+"/history.jsonl");
  auto t0=chrono::steady_clock::now();
  auto elapsed=[&]{return chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now()-t0).count();};
  int rounds=0,attempts=0;
  do{
    int n=min(MAX_FORKS-attempts,threads*(seconds<10?2:8));
    collect(data,player.frozen,seed,depth,threads,n,attempts+1);
    attempts+=n; rounds++;
    log<<"{\"round\":"<<rounds<<",\"attempts\":"<<attempts<<",\"usable\":"
       <<data.positions.size()<<",\"seconds\":"<<elapsed()<<"}"<<endl;
    if(attempts>=MAX_FORKS && elapsed()<seconds) throw runtime_error("safety cap");
  }while(elapsed()<seconds);
  int collectionSeconds=elapsed();
  if(data.positions.empty()) throw runtime_error("no forks");
  Trace a,b;
  player.full=discover(data.fit,data.confirm,F,a);
  player.immediate=discover(data.fit,data.confirm,LATE,b);
  writeModel(folder+"/best.txt",player);
  Player frozen=readModel(folder+"/best.txt");
  ofstream out;
  out.exceptions(ios::failbit|ios::badbit); out.open(folder+"/training.json");
  out<<"{\"seed\":"<<seed<<",\"seconds\":"<<elapsed()<<",\"collection_seconds\":"<<collectionSeconds
     <<",\"depth\":"<<depth<<",\"fork_depth\":4,\"threads\":"<<threads<<",\"rounds\":"<<rounds
     <<",\"attempts\":"<<attempts<<",\"skipped\":"<<data.skips
     <<",\"games\":"<<2*(attempts-data.skips)<<",\"repeats_removed\":"<<data.duplicates
     <<",\"unique_forks\":"<<data.positions.size()<<",\"fit\":"<<data.fit.size()
     <<",\"confirm\":"<<data.confirm.size()<<",\"test\":"<<data.test.size()
     <<",\"retained_cutoffs\":"<<data.cutoffs<<",\"retained_ordinary_draws\":"<<data.draws
     <<",\"full\":";
  writeTrace(out,a); out<<",\"immediate\":"; writeTrace(out,b);
  out<<",\"held_out\":"; heldOut(out,data.test,frozen); out<<"}"<<endl;
}
} // namespace joint
#ifndef CHESS_JOINT_TEST
int main(int argc,char**argv) try {
  init();
  vector<string> a(argv+1,argv+argc);
  using namespace joint;
  if(a.size()==7 && a[0]=="train")
    learn(a[1],a[2],number(a[3],900),number(a[4],32),number(a[5],2),number(a[6],100000000));
  else if(a.size()==4 && (a[0]=="serve"||a[0]=="explain"||a[0]=="measure"))
    respond(readModel(a[1]),parseMode(a[3]),number(a[2],4),a[0]=="explain",a[0]=="measure");
  else throw invalid_argument("see CHESS-JOINT.md");
  return 0;
}catch(const exception&e){ cerr<<e.what()<<endl; return 2; }
#endif
