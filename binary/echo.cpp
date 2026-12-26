// Causal Spectrum, milestone 5. Integer transition memory, choice and time.
// The referee supplies a signed tile grid and an action menu. Only fit()
// reads demonstrated successors. No chess executor is linked here.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using I = int64_t;
using Row = vector<int>;
using Table = vector<Row>;
using Board = array<int, 64>;
enum {META, EDIT, DIST, KEY, MOVE, GRID, TEXT, VALUE, JOINT, CLOCK, POSITION, TABLES};
array<Table,TABLES> db;
string root;

// Numeric JSON with a fixed three-level schema. All fields are decimal integers.
void save(string name) {
    ofstream f(root+"/"+name+".json");
    f << '[';
    for (int t=0;t<TABLES;t++) {
        if(t) f << ",\n";
        f << '[';
        bool sep=false;
        for(const auto &r:db[t]) {
            if(sep) f << ',';
            sep=true;
            f << '[';
            for(size_t i=0;i<r.size();i++) f << (i?",":"") << r[i];
            f << ']';
        }
        f << ']';
    }
    f << "]\n";
    f.close();
    if(!f) throw runtime_error("cannot save checkpoint");
}
void load(string name) {
    ifstream f(root+"/"+name+".json");
    auto take=[&](char c){char x; if(!(f>>x) || x!=c) throw runtime_error("invalid checkpoint");};
    take('[');
    for(int t=0;t<TABLES;t++) {
        if(t) take(',');
        take('[');
        while(f.peek()!=']') {
            if(!db[t].empty()) take(',');
            take('[');
            Row r;
            while(f.peek()!=']') {
                if(!r.empty()) take(',');
                int v;
                if(!(f>>v)) throw runtime_error("invalid integer");
                r.push_back(v);
            }
            take(']');
            db[t].push_back(r);
        }
        take(']');
    }
    take(']');
    if(db[META].at(0).at(0)!=1) throw runtime_error("unknown version");
}
int fileOf(int i){return i&7;}
int rankOf(int i){return i>>3;}
int from(int m){return m&63;}
int dest(int m){return (m>>6)&63;}
int dist(int i,int j){return max(abs(fileOf(i)-fileOf(j)),abs(rankOf(i)-rankOf(j)));}
int center(int i){return max(abs(2*fileOf(i)-7),abs(2*rankOf(i)-7))>>1;}
string square(int i){return string(1,'a'+fileOf(i))+char('1'+rankOf(i));}
int sign(int x){return (x>0)-(x<0);}
struct State {
    int side,ply,last;
    Board b;
};
struct Sample:State {
    Board next;
    Row moves;
    int action;
    string san;
};
bool readSample(istream &f, Sample &s) {
    if(!(f>>s.side>>s.ply>>s.last>>s.action)) return false;
    for(int &v:s.b) f>>v;
    for(int &v:s.next) f>>v;
    int n; f>>n;
    if(!f || n<=0 || n>256) throw runtime_error("bad menu");
    s.moves.resize(n);
    for(int &m:s.moves) f>>m;
    if(!(f>>s.san)) throw runtime_error("truncated example");
    return true;
}

// Geometry describes threats on a given grid. No actions are executed.
struct Attack {
    int count=0,least=7,at=-1;
    void add(int kind,int i){count++; least=min(least,kind); at=i;}
};
constexpr int dx[]={1,-1,0,0,1,1,-1,-1,1,1,-1,-1,2,2,-2,-2};
constexpr int dy[]={0,0,1,-1,1,-1,1,-1,2,-2,2,-2,1,-1,1,-1};
bool inside(int x,int y){return (unsigned)x<8 && (unsigned)y<8;}
Attack attacks(const Board &b,int sq,int side,int skip=-1) {
    Attack a;
    for(int d=0;d<16;d++) {
        int x=fileOf(sq)+dx[d], y=rankOf(sq)+dy[d];
        for(int k=1;inside(x,y);k++,x+=dx[d],y+=dy[d]) {
            int i=x+8*y, v=i==skip?0:b[i]*side;
            if(d>=8){if(v==2) a.add(2,i);break;}
            if(!v) continue;
            if(v==5 || v==(d<4?4:3) || (k==1 && (v==6 || (d>=4 && v==1 && dy[d]==-side))))
                a.add(v,i);
            break;
        }
    }
    return a;
}
int king(const Board &b,int side) {
    auto it=find(b.begin(),b.end(),side*6);
    return it==b.end()?0:int(it-b.begin());
}
// A local pressure cue. Pinned defenders, promotions and en passant can
// make geometric escape counts disagree with the actual number of replies.
int pressure(const Board &b,int k,int side, Attack check) {
    if(!check.count) return 0;
    for(int d=0;d<8;d++) {
        int x=fileOf(k)+dx[d], y=rankOf(k)+dy[d], j=x+8*y;
        if(inside(x,y) && b[j]*side<=0 && !attacks(b,j,-side,k).count) return 1;
    }
    if(check.count>1) return 3;
    int j=check.at;
    if(attacks(b,j,side,k).count) return 2;
    if(abs(b[j])!=2) {
        int step=sign(fileOf(k)-fileOf(j))+8*sign(rankOf(k)-rankOf(j));
        for(j+=step;j!=k;j+=step) if(attacks(b,j,side,k).count) return 2;
    }
    return 3;
}

// Group noisy histories by equality of their entire empirical distributions
// over paired (relative grid edits, notation pattern) outcomes.
using Counts=map<int,int>;
map<int,Counts> evidence;
map<Row,int> patterns;
array<int,8192> address;
int context(const State &s,int m,bool coarse) {
    int i=from(m), j=dest(m), x=fileOf(j)-fileOf(i);
    int base=(abs(s.b[i])*2+int(s.b[j]!=0))*8+(m>>12);
    return base*64+(coarse?0:1+(clamp(x,-3,3)+3)*7+
                    clamp((rankOf(j)-rankOf(i))*s.side,-3,3)+3);
}
void observe(const Sample &s) {
    int i=from(s.action), j=dest(s.action);
    Row patch={s.next[i]*s.side,s.next[j]*s.side,0};
    for(int z=0;z<64;z++) if(z!=i && z!=j && s.next[z]!=s.b[z]) {
        patch.push_back((z^(s.side<0?56:0))-(i^(s.side<0?56:0)));
        patch.push_back(s.next[z]*s.side);
        patch[2]++;
    }
    string name=s.san;
    // Predict the stem here, then attach check on the predicted grid.
    if(name.back()=='+' || name.back()=='#') name.pop_back();
    auto pos=name.find(square(j));
    if(pos!=string::npos) name.replace(pos,2,"@");
    if(name.size()>1 && name[1]=='x' && name[0]=='a'+fileOf(i)) name[0]='%';
    for(char c:name) patch.push_back(c);
    int id=patterns.emplace(patch,int(patterns.size())).first->second;
    for(bool coarse:{false,true}) evidence[context(s,s.action,coarse)][id]++;
}
void indexMemory() {
    address.fill(-1);
    for(auto &r:db[KEY]) address.at(r[0])=r[1];
}
void compileMemory() {
    db[EDIT].resize(patterns.size());
    for(auto &[patch,id]:patterns) db[EDIT][id]=patch;
    map<Row,int> classes;
    int conflicts=0;
    for(auto &[key,h]:evidence) {
        int divisor=0, best=-1, winner=0;
        for(auto [id,n]:h) {
            divisor=gcd(divisor,n);
            if(n>best) best=n,winner=id;
        }
        Row primitive={winner};
        for(auto [id,n]:h) {
            primitive.push_back(id);
            primitive.push_back(n/divisor);
        }
        auto [it,inserted]=classes.emplace(primitive,int(classes.size()));
        if(inserted) db[DIST].push_back(primitive);
        // Store the scale too, so all raw counts are recoverable for a split.
        db[KEY].push_back({key,it->second,divisor});
        conflicts+=h.size()>1;
    }
    indexMemory();
    cerr<<"contexts "<<address.size()<<" available, "<<evidence.size()<<" seen, "
        <<classes.size()<<" classes, "<<conflicts<<" mixed, "<<patterns.size()<<" outcomes\n";
}
int forecast(const State &s,int m,Board &b) {
    b=s.b;
    int cls=address[context(s,m,false)];
    if(cls<0) cls=address[context(s,m,true)];
    if(cls<0) return -1; // hold frame on unsupported context
    int id=db[DIST][cls][0], flip=s.side<0?56:0;
    const Row &r=db[EDIT][id];
    b[from(m)]=s.side*r[0];
    b[dest(m)]=s.side*r[1];
    for(int t=3;t<3+2*r[2];t+=2) {
        int idx=(from(m)^flip)+r[t];
        if(idx>=0 && idx<64) b[idx^flip]=s.side*r[t+1];
    }
    return id;
}
string notation(const State &s,int m,const Board &b,int id) {
    if(id<0) return "?";
    const Row &r=db[EDIT][id];
    string name;
    for(size_t t=3+2*r[2];t<r.size();t++) {
        if(r[t]=='@') name+=square(dest(m));
        else name+=r[t]=='%'?char('a'+fileOf(from(m))):char(r[t]);
    }
    int k=king(b,-s.side);
    auto check=attacks(b,k,s.side);
    if(check.count) name+=pressure(b,k,-s.side,check)==3?'#':'+';
    return name;
}

// Binary partitions over compact context variables. Maximize the exact
// reduction of squared error, d² / (left * right * total), with integer
// cross products. Store counts at every node including rejected splits.
constexpr int WIDTH=40, HISTORY=5, SYMBOLS=16, SCALE=65536;
struct Record {array<uint8_t,WIDTH> x{}; uint8_t y=0;};
using Batch=vector<Record>;
using Wide=__int128;
int grow(Batch::iterator begin,Batch::iterator end,int table,int first,int limit,
         int depth,int minimum,int prior) {
    const I n=end-begin;
    assert(n>0 && n<=6000000);
    int hits=0;
    for(auto it=begin;it!=end;++it) hits+=it->y;
    assert(hits<=196121);
    int id=int(db[table].size());
    int rate=int((I(hits)*SCALE+32LL*prior)/(n+32));
    db[table].push_back({-1,0,0,rate,hits,int(n)});
    if(n<2*minimum || depth==0 || hits<4 || hits==n) return id;
    struct Cell {int n=0,y=0;};
    Cell counts[WIDTH][256]={};
    for(auto it=begin;it!=end;++it)
        for(int f=first;f<limit;f++) {
            auto &c=counts[f][it->x[f]];
            c.n++;
            c.y+=it->y;
        }
    int best=-1,cut=0;
    // For one parent n is constant. Minimum gain is 1/2 example.
    Wide num=n,den=2;
    for(int f=first;f<limit;f++) {
        I l=0,h=0;
        for(int j=0;j<255;j++) {
            auto c=counts[f][j];
            if(!c.n) continue;
            l+=c.n; h+=c.y;
            if(n-l<minimum) break;
            if(l<minimum) continue;
            I d=h*n-l*hits;
            Wide a=Wide(d)*d,b=l*(n-l);
            if(a*den>num*b) best=f,cut=j,num=a,den=b;
        }
    }
    if(best>=0) {
        auto middle=partition(begin,end,[&](const Record &r){return r.x[best]<=cut;});
        grow(begin,middle,table,first,limit,depth-1,minimum,rate);
        int right=grow(middle,end,table,first,limit,depth-1,minimum,rate);
        auto &node=db[table][id];
        node[0]=best; node[1]=cut; node[2]=right;
    }
    return id;
}
void train(Batch &rows,int table,int first,int limit,int minimum,int depth) {
    if(rows.empty()) throw runtime_error("empty batch");
    grow(rows.begin(),rows.end(),table,first,limit,depth,minimum,2048);
    cerr<<"table "<<table<<" samples "<<rows.size()<<" nodes "<<db[table].size()<<'\n';
}
int predict(int table,const Record &r) {
    int ix=0;
    for(;;) {
        auto &node=db[table][ix];
        if(node[0]<0) return node[3];
        ix=r.x[node[0]]<=node[1]?ix+1:node[2];
    }
}
Record symbols(const State &s,int m) {
    int i=from(m),j=dest(m),h=s.last,flip=s.side<0?56:0;
    Record r;
    int a=i^flip, b=j^flip;
    int x[]={h?dist(dest(h),j):8,h?dist(dest(h),i):8,h?dist(from(h),j):8,
             h?rankOf(dest(h)^flip):8,h?fileOf(dest(h)):8,
             min(255,s.ply),fileOf(a),rankOf(a),fileOf(b),rankOf(b),center(a),center(b),
             dist(a,b),m>>12,abs(fileOf(i)-fileOf(j)),7+rankOf(b)-rankOf(a)};
    copy(x,x+SYMBOLS,r.x.begin());
    return r;
}
// Include threats against the opponent's best exposed tile. Both sides use
// the same geometry. This feature examines only the model's forecast.
int threat(const Board &b,int i,int side) {
    int piece=b[i]*side, best=0;
    for(int d=0;d<16;d++) {
        if(piece==1 && (d<4 || d>=8 || dy[d]!=side)) continue;
        if((piece==2)!=(d>=8) || (piece==3 && d<4) || (piece==4 && d>=4)) continue;
        int x=fileOf(i)+dx[d],y=rankOf(i)+dy[d];
        for(;inside(x,y);x+=dx[d],y+=dy[d]) {
            int j=x+8*y,v=-b[j]*side;
            if(v>0 && v<6 && (v>piece || !attacks(b,j,-side).count)) best=max(best,v);
            if(v || piece<3 || piece==6) break;
        }
    }
    return best;
}
Record describe(const State &s,int m,Board &q) {
    Record r=symbols(s,m);
    int id=forecast(s,m,q);
    int i=from(m),j=dest(m),t=s.side,k=king(q,-t);
    int a=abs(s.b[i]),b=abs(s.b[j]),v=abs(q[j]);
    Attack hit=attacks(q,j,-t), guard=attacks(q,j,t);
    Attack risk=attacks(s.b,i,-t), cover=attacks(s.b,i,t);
    Attack check=attacks(q,k,t);
    int x[]={a,b,v,hit.count,hit.least,guard.count,guard.least,
        risk.count,risk.least,cover.count,cover.least,pressure(q,k,-t,check),
        int(attacks(q,king(q,t),-t).count>0),dist(i,k),dist(j,k),
        int(hit.count && (!guard.count || hit.least<v)),int(risk.count && (!cover.count || risk.least<a)),
        7+b-a,7+b-(hit.count?v:0),7+b-(hit.count && (!guard.count || hit.least<v)?v:0),
        threat(q,j,t),int(id<0?0:db[EDIT][id][2]),center(k),check.count};
    static_assert(sizeof(x)/sizeof(*x)==WIDTH-SYMBOLS);
    copy(x,x+WIDTH-SYMBOLS,r.x.begin()+SYMBOLS);
    return r;
}

// Terminal evidence for each type of surplus, and for each liability left
// en prise. Compare wins/losses with the side holding the surplus aligned.
using Balance=array<int,16>;
Balance inventory(const Board &b,int next) {
    Balance x{};
    for(int i=0;i<64;i++) {
        int v=b[i], a=abs(v), t=sign(v);
        if(!a || a==6) continue;
        x[a]+=t;
        if(t!=next) {
            auto hit=attacks(b,i,next);
            if(hit.count && (hit.least<a || !attacks(b,i,t).count)) x[5+a]+=t;
        }
        if(a==1) {
            int y=rankOf(i^(t<0?56:0));
            x[11]+=t*(y>=5); x[12]+=t*(y>=6);
        }
    }
    return x;
}
struct Trial {
    vector<Balance> states;
    array<I,16> numerator{},denominator{};
    int games=0;
    void finish(int winner) {
        games++;
        // One game contributes at most 4096 units to each measurement.
        if(!states.empty()) for(int j=1;j<=12;j++) {
            I n=0,d=0;
            for(auto &x:states) n+=winner*sign(x[j]),d+=(x[j]!=0);
            numerator[j]+=4096*n/I(states.size());
            denominator[j]+=4096*d/I(states.size());
        }
        states.clear();
    }
    void commit() {
        // Opponent-to-move exposure is measured relative to material already
        // counted. Always save the sufficient statistics, even on a tie.
        for(int j=0;j<16;j++) {
            int val=int(numerator[j]*256/(denominator[j]+4096*32));
            if(j>=6 && j<=10) val-=db[VALUE][j-5][0];
            if(j==11) val-=db[VALUE][1][0];
            if(j==12) val-=db[VALUE][1][0]+db[VALUE][11][0];
            db[VALUE][j]={val,int(numerator[j]),int(denominator[j])};
        }
        db[META][0][2]=games;
    }
};
int value(const Board &b,int side) {
    auto x=inventory(b,-side);
    int total=0;
    for(int j=1;j<=12;j++) total+=x[j]*db[VALUE][j][0];
    return total*side;
}
// A base-two score on an integer lattice. Use only shifts and truncation.
int logScore(int n) {
    n=max(n,1);
    int k=0;
    while((1<<(k+1))<=n) k++;
    return 256*k+((n-(1<<k))*256>>k);
}
using Ranking=vector<pair<int,int>>;
Ranking rankMoves(const State &s,const Row &moves,char mode) {
    Ranking list;
    bool practiced=mode=='P';
    for(int m:moves) {
        Board q;
        Record r=mode=='T'?symbols(s,m):describe(s,m,q);
        int t=mode=='T'?TEXT:mode=='B'?GRID:MOVE;
        int score=logScore(predict(t,r));
        if(practiced) score+=2*value(q,s.side);
        list.emplace_back(-score,m);
    }
    sort(list.begin(),list.end());
    return list;
}
uint32_t seed=779231;
int sample(const Ranking &list) {
    // Approximate 2^(score/256) by linear interpolation, with an extra
    // half-power to emphasize stronger moves during self-play.
    Row weights;
    int sum=0;
    for(auto [cost,m]:list) {
        int d=min(4096,3*(cost-list.front().first)/2);
        int w=(65536-128*(d&255))>>(d>>8);
        weights.push_back(w);
        sum+=w;
    }
    seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
    int pick=int(seed%uint32_t(sum));
    for(size_t i=0;i<list.size();i++) if((pick-=weights[i])<0) return list[i].second;
    throw runtime_error("empty lottery");
}

// Predict the current player's elapsed time before observing the choice.
// Reuse the frozen action partition to summarize all possible next states.
struct Timing { Record r; int game,ply; };
vector<Timing> timing(string data,string clocks) {
    vector<Timing> batch;
    ifstream f(data), clk(clocks);
    int game=-1;
    Sample s;
    while(readSample(f,s)) {
        int base,inc,left,other,prev,rival,dt;
        if(!(clk>>base>>inc>>left>>other>>prev>>rival>>dt)) throw runtime_error("clock alignment");
        if(!s.ply) game++;
        if(dt<0) continue;
        Record r;
        r.y=dt>=2;
        int clockVars[]={s.ply,base/5,inc,left,other,prev,rival,left/5,other/5,
                         left*64/max(1,base),other*64/max(1,base)};
        for(int i=0;i<11;i++) r.x[i]=min(255,clockVars[i]);
        int high=0,second=0,total=0,takes=0,checks=0,free=0;
        Record top;
        for(int m:s.moves) {
            Board q;
            auto a=describe(s,m,q);
            int z=predict(MOVE,a);
            if(z>high) {second=high;high=z;top=a;}
            else second=max(second,z);
            total+=z;
            takes+=a.x[17]!=0;
            checks+=a.x[27]!=0;
            free+=a.x[17] && !a.x[19];
        }
        int vars[]={int(s.moves.size()),takes,checks,free,high>>9,second>>9,
                    (high-second)>>9,high*128/max(1,total),second*128/max(1,high),
                    int(attacks(s.b,king(s.b,s.side),-s.side).count!=0),
                    top.x[0],top.x[1],top.x[16],top.x[17],top.x[19],top.x[23],
                    top.x[27],top.x[31],top.x[32],top.x[36]};
        for(int j=0;j<20;j++) r.x[11+j]=min(vars[j],255);
        batch.push_back({r,game,s.ply});
    }
    int more;
    if(!f.eof() || clk>>more || batch.empty()) throw runtime_error("timing data");
    return batch;
}
void clockTest(string data,string clocks) {
    const auto rows=timing(data,clocks);
    map<int,size_t> donor;
    for(size_t i=0;i<rows.size();i++) donor[rows[i].ply]=i;
    ofstream file(root+"/clock.tsv");
    file<<"game\tply\ty\tjoint\tclock\tposition\tshuffled\tpooled\n";
    for(size_t i=0;i<rows.size();i++) {
        const auto &[r,g,p]=rows[i];
        Record mixed=rows[donor[p]].r;
        copy_n(r.x.begin(),11,mixed.x.begin());
        donor[p]=i;
        Record pos=r; pos.x[10]=pos.x[0];
        int a=predict(JOINT,r),b=predict(CLOCK,r),c=predict(POSITION,pos);
        file<<g<<'\t'<<p<<'\t'<<int(r.y)<<'\t'<<a<<'\t'<<b<<'\t'<<c<<'\t'
            <<predict(JOINT,mixed)<<'\t'<<(b+c)/2<<'\n';
    }
}
void fit(string data,string clocks) {
    Sample s;
    ifstream f(data);
    int n=0;
    while(readSample(f,s)) {
        if(++n>196121) throw runtime_error("training limit");
        observe(s);
    }
    if(!f.eof() || !n) throw runtime_error("bad data");
    db[META]={{1,n,0}};
    db[VALUE].resize(16,Row(3));
    compileMemory();
    f.clear();f.seekg(0);
    Batch rows;
    rows.reserve(6000000);
    int correct=0;
    while(readSample(f,s)) {
        for(int m:s.moves) {
            Board q;
            auto r=describe(s,m,q);
            r.y=m==s.action;
            if(r.y) correct+=q==s.next;
            rows.push_back(r);
        }
    }
    cerr<<"grid reconstruction train "<<correct<<"/"<<n<<"\n";
    train(rows,MOVE,0,WIDTH,160,16);
    train(rows,GRID,HISTORY,WIDTH,160,16);
    train(rows,TEXT,0,SYMBOLS,160,16);
    rows.clear();
    for(auto &e:timing(data,clocks)) rows.push_back(e.r);
    train(rows,JOINT,0,31,500,10);
    train(rows,CLOCK,0,11,500,10);
    // Include the same ply counter in the position-only control.
    for(auto &r:rows) r.x[10]=r.x[0];
    train(rows,POSITION,10,31,500,10);
    save("watch");
}

void serve(bool self) {
    Trial trial;
    State s;
    char op;
    while(cin>>op) {
        if(op=='Q') {
            if(self) {
                if(!trial.states.empty() || trial.games!=2048) throw runtime_error("incomplete practice");
                trial.commit();
                save("model");
            }
            return;
        }
        if(self && op=='E') {
            int result;
            if(!(cin>>result) || abs(result)>1 || trial.games>=2048) throw runtime_error("invalid result");
            trial.finish(result);
            continue;
        }
        if((self && op!='S') || string("SWPBTF").find(op)==string::npos)
            throw runtime_error("unknown command");
        cin>>s.side>>s.ply>>s.last;
        for(int &v:s.b) cin>>v;
        int n;
        if(!(cin>>n)) throw runtime_error("bad query");
        if(op=='F') {
            Board q;
            int id=forecast(s,n,q);
            for(int v:q) cout<<v<<' ';
            cout<<notation(s,n,q,id)<<endl;
            continue;
        }
        if(n<1 || n>256) throw runtime_error("invalid menu");
        Row moves(n);
        for(int &m:moves) cin>>m;
        if(self && s.ply>=8 && (s.ply-8)%3==0) trial.states.push_back(inventory(s.b,s.side));
        auto list=rankMoves(s,moves,op);
        if(self) cout<<sample(list)<<endl;
        else {
            for(size_t i=0;i<list.size();i++) cout<<(i?" ":"")<<list[i].second;
            cout<<endl;
        }
    }
    throw runtime_error("missing end command");
}
#ifndef ECHO_LIBRARY
int main(int argc,char **argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if(argc<3) throw runtime_error("fit|self|score|clock OUT [rows clocks]");
    string mode=argv[1];
    root=argv[2];
    if(mode=="fit" && argc==5) fit(argv[3],argv[4]);
    else {
        load(mode=="self"?"watch":"model");
        indexMemory();
        if(mode=="clock" && argc==5) clockTest(argv[3],argv[4]);
        else if(mode=="self" || mode=="score") serve(mode=="self");
        else throw runtime_error("check arguments");
    }
}
#endif
