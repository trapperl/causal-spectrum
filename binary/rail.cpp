// Integer observation filter. No human game files, referee or simulator here.
#define ECHO_LIBRARY
#include "echo.cpp"
#include "rail_choice.h"
#include "rail_camera.h"
#include <set>

namespace rail {
using lens::Frame;
using lens::Costs;
lens::Camera eye;
railchoice::Policy groups;
constexpr int N=4096, LAG=36, BINS=2*LAG+1, WIDTH_BEAM=12;
using Sound=array<array<int16_t,N>,3>;
using Cost=array<int,64>;
using Lags=array<int,3>;
struct Audio {Cost lift{},land{};};
template<class Packet> void receive(Packet &p) {
    if(!cin.read(reinterpret_cast<char*>(&p),sizeof p)) throw runtime_error("short sensor packet");
}
Board initial() {
    return {4,2,3,5,6,3,2,4, 1,1,1,1,1,1,1,1,
            0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
            0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
            -1,-1,-1,-1,-1,-1,-1,-1, -4,-2,-3,-5,-6,-3,-2,-4};
}
Board nearest(const Costs &v,int &margin) {
    Board b; margin=1024;
    for(int j=0;j<64;j++) {
        auto &r=v[j];
        int a=int(min_element(r.begin(),r.end())-r.begin());
        b[j]=a-6;
        for(int k=0;k<13;k++) if(a!=k) margin=min(margin,r[k]);
    }
    return b;
}
// Align broad-band attacks without using absolute loudness or onset time.
Lags measure(const Sound &s,int begin) {
    int peak=0;
    for(int j=72;j<1100;j++) peak=max(peak,abs(int(s[0][begin+j])));
    if(peak<500) return {-1,-1,-1};
    Lags l{};
    for(int k=0;k<3;k++) {
        const auto &a=s[k==2?1:0], &b=s[k==0?1:2];
        I high=0;
        for(int d=-LAG;d<=LAG;d++) {
            I c=0;
            for(int t=begin+72;t<begin+1100;t++) c+=int(a[t])*int(b[t+d]);
            if(c>high) high=c,l[k]=d+LAG;
        }
    }
    return l;
}

// Three empirical laws of arrival-time differences at each visible square.
// Pool lift and landing events. Preserve exact integer counts. Interpolate
// adjacent lag bins and convert probability ratios to Echo's integer scale.
struct Hearing {
    using Bins=array<int,BINS>;
    array<array<Bins,64>,3> counts{},penalty{};
    void observe(const Lags &l,int square) {
        if(l[0]>=0) for(int k=0;k<3;k++) counts[k][square][l[k]]++;
    }
    void finish() {
        for(int k=0;k<3;k++) for(int j=0;j<64;j++) {
            auto &b=counts[k][j];
            int total=accumulate(b.begin(),b.end(),0);
            if(total<1 || total>16384) throw runtime_error("bad acoustic coverage");
            for(int i=0;i<BINS;i++) {
                int hits=2*b[i]+(i>0?b[i-1]:0)+(i+1<BINS?b[i+1]:0);
                penalty[k][j][i]=logScore(4*total+BINS)-logScore(hits+1);
            }
        }
    }
    Cost costs(const Lags &l,int pairs) const {
        Cost r{};
        if(l[0]<0) return r;
        for(int k=0;k<pairs;k++)
            for(int i=0;i<64;i++) r[i]+=penalty[k][i][l[k]];
        int best=*min_element(r.begin(),r.end());
        for(int &v:r) v=min(3584,(v-best)*2/(pairs+1));
        return r;
    }
    Audio hear(const Sound &s,int pairs=3) const {
        return {costs(measure(s,0),pairs),costs(measure(s,N/2),pairs)};
    }
    void saveTo(ostream &f) const {
        for(auto &h:counts) for(auto &bins:h) {
            for(auto count:bins) f<<count<<' ';
            f<<'\n';
        }
    }
    void loadFrom(istream &f) {
        for(auto &h:counts) for(auto &bins:h) for(int &x:bins)
            if(!(f>>x) || x<0 || x>16384) throw runtime_error("bad hearing model");
        finish();
    }
} ear;

void calibrate(const string &path) {
    Frame image;
    Board card=initial(),mirror=card;
    for(int i=0;i<64;i++) mirror[i]=card[i^7];
    for(int i=0;i<512;i++) {
        receive(image);eye.observe(image,i%2?mirror:card);
    }
    eye.finish();
    int used=0;
    for(int sample=0;sample<8192;sample++) {
        int a,b;
        receive(image);Board before=nearest(eye.costs(image),a);
        receive(image);Board after=nearest(eye.costs(image),b);
        Sound s;receive(s);
        int x=-1,y=-1,changes=0;
        for(int j=0;j<64;j++) if(before[j]!=after[j]) {
            changes++;
            if(!after[j]) x=j;
            else y=j;
        }
        if(changes!=2 || x<0 || y<0 || min(a,b)<128) continue;
        ear.observe(measure(s,0),x);
        ear.observe(measure(s,N/2),y);
        used++;
    }
    if(cin.peek()!=EOF) throw runtime_error("extra calibration data");
    ear.finish();
    ofstream f(path);
    f<<1<<' '<<used<<'\n';
    eye.write(f);
    ear.saveTo(f);
    f.close();
    if(!f) throw runtime_error("cannot save sensor memory");
    cerr<<"Aligned "<<used<<" camera changes with lift and landing sounds.\n";
}

struct Hypothesis:State {
    int rights=15,ep=-1,cost=0;
    array<int,8> path{};
    bool reset=false;
    Hypothesis() {side=1;ply=0;last=0;b=initial();}
};
using Beam=vector<Hypothesis>;

// Generate geometric candidates on the hypothesized grid. The learned
// post-action grid determines king exposure. Never ask about the real game.
Row geometry(const Hypothesis &s) {
    Row list;
    int t=s.side;
    for(int i=0;i<64;i++) {
        int a=s.b[i]*t;
        if(a<=0) continue;
        auto push=[&](int j){
            if(a==1 && (j<8 || j>=56))
                for(int p=2;p<=5;p++) list.push_back(i+64*j+4096*p);
            else list.push_back(i+64*j);
        };
        if(a==1) {
            int u=i+8*t;
            if(u<0 || u>=64) continue;
            if(!s.b[u]) {
                push(u);
                if(rankOf(i)==(t==1?1:6) && !s.b[u+8*t]) push(u+8*t);
            }
            for(int j:{u-1,u+1}) if(j>=0 && j<64 && abs(fileOf(i)-fileOf(j))==1 &&
                (s.b[j]*t<0 || (s.ep==j && !s.b[j] && s.b[j-8*t]==-t))) push(j);
            continue;
        }
        for(int d=0;d<16;d++) {
            if((a==2)!=(d>=8) || (a==3 && d<4) || (a==4 && d>=4)) continue;
            int x=fileOf(i)+dx[d],y=rankOf(i)+dy[d];
            while(inside(x,y)) {
                int j=x+8*y;
                if(s.b[j]*t>0) break;
                if(s.b[j]!=-6*t) push(j);
                if(s.b[j] || a==2 || a==6) break;
                x+=dx[d];y+=dy[d];
            }
        }
        if(a==6 && i==(t==1?4:60) && !attacks(s.b,i,-t).count) {
            int r=s.rights>>(t==1?0:2);
            if((r&1) && !s.b[i+1] && !s.b[i+2] && s.b[i+3]==4*t
                && !attacks(s.b,i+1,-t,i).count) push(i+2);
            if((r&2) && !s.b[i-1] && !s.b[i-2] && !s.b[i-3] && s.b[i-4]==4*t
                && !attacks(s.b,i-1,-t,i).count) push(i-2);
        }
    }
    return list;
}
bool supported(const State &s,int m) {
    return address[context(s,m,false)]>=0 || address[context(s,m,true)]>=0;
}
void update(Hypothesis &q,const Hypothesis &p,int m,int hidden) {
    int i=from(m),j=dest(m);
    q.side=-p.side; q.last=m; q.ply=p.ply+1;
    q.rights=p.rights;
    if(abs(p.b[i])==6) q.rights&=p.side==1?12:3;
    for(int z:{i,j}) {
        if(z==7) q.rights&=14;
        if(z==0) q.rights&=13;
        if(z==63) q.rights&=11;
        if(z==56) q.rights&=7;
    }
    q.ep=(abs(p.b[i])==1 && abs(i-j)==16)?(i+j)/2:-1;
    q.path=p.path;
    if(hidden>=0) q.path[hidden]=m;
    q.reset=false;
}
void menus() {
    Hypothesis s;
    while(cin>>s.side>>s.ply>>s.last>>s.rights>>s.ep) {
        for(int &v:s.b) cin>>v;
        Row moves=geometry(s);
        sort(moves.begin(),moves.end());
        for(int m:moves) {
            Board q;
            if(forecast(s,m,q)>=0 && !attacks(q,king(q,s.side),-s.side).count) cout<<m<<' ';
        }
        cout<<'\n';
    }
}

// Score complete histories, keeping distinct plausible continuations until
// more evidence arrives. Do not collapse two paths with the same final grid:
// the question asks which actions happened, including their order.
enum Prior {TREE,GROUP,FLAT};
int score(const State &s,const Record &r,const Board &q,Prior method) {
    if(method==FLAT) return 0;
    int v=method==GROUP?groups.score(r):logScore(predict(MOVE,r));
    return v+2*value(q,s.side);
}
bool earlier(const Hypothesis &x,const Hypothesis &y) {
    if(x.cost!=y.cost) return x.cost<y.cost;
    if(x.last!=y.last) return x.last<y.last;
    return x.path<y.path;
}
int bestNext(const Hypothesis &s,Prior method) {
    pair<int,int> best={1000000000,0};
    for(int m:geometry(s)) if(supported(s,m)) {
        Board q;
        auto r=describe(s,m,q);
        if(!r.x[28]) best=min(best,make_pair(-score(s,r,q,method),m));
    }
    return best.second;
}
void step(Beam &beam,const Costs *view,const Audio &sound,Prior method,int hidden) {
    Beam candidates;
    candidates.reserve(beam.size()*48);
    for(const auto &p:beam) {
        int best=-1000000000;
        size_t start=candidates.size();
        for(int m:geometry(p)) if(supported(p,m)) {
            Hypothesis q;
            auto r=describe(p,m,q.b);
            if(r.x[28]) continue;
            update(q,p,m,hidden);
            int prior=score(p,r,q.b,method);
            best=max(best,prior);
            int visual=0;
            if(view) for(int j=0;j<64;j++) visual+=(*view)[j][q.b[j]+6];
            q.cost=p.cost+visual*12+sound.lift[from(m)]+sound.land[dest(m)]-prior/2;
            candidates.push_back(q);
        }
        for(size_t k=start;k<candidates.size();k++) candidates[k].cost+=best/2;
    }
    if(candidates.empty()) {
        // No supported action. Stay uncertain, never query the referee.
        Hypothesis missed=beam.front();
        missed.side=-missed.side;missed.last=0;missed.ep=-1;missed.ply++;
        missed.reset=false;
        candidates.push_back(missed);
    }
    int margin=0;
    Board obs{};
    if(view) obs=nearest(*view,margin);
    if(view && margin>=180 && count(obs.begin(),obs.end(),6)==1 && count(obs.begin(),obs.end(),-6)==1) {
        // Keep consistent histories if any survive. A trustworthy new image
        // can recover the tiles even if all the path hypotheses were wrong.
        auto end=remove_if(candidates.begin(),candidates.end(),[&](const auto &s){return s.b!=obs;});
        if(end==candidates.begin()) {
            // remove_if does not move any elements when every item fails.
            auto h=*min_element(candidates.begin(),candidates.end(),earlier);
            h.b=obs;h.reset=true;
            candidates.assign(1,h);
        } else candidates.erase(end,candidates.end());
    }
    size_t n=min(size_t(WIDTH_BEAM),candidates.size());
    partial_sort(candidates.begin(),candidates.begin()+n,candidates.end(),earlier);
    candidates.resize(n);
    int floor=candidates.front().cost;
    for(auto &h:candidates) h.cost-=floor;
    beam=move(candidates);
}
string pack(const Board &b) {
    string out;
    for(int v:b) out+=char('A'+6+v);
    return out;
}
void emit(int game,const string &mode,const Beam &beam,int hidden,Prior method) {
    const auto &s=beam.front();
    cout<<game<<' '<<s.ply<<' '<<mode<<' '<<s.last<<' '<<pack(s.b)<<' '
        <<s.rights<<' '<<s.ep<<' '<<s.reset<<' '<<(beam.size()>1?beam[1].cost:-1)
        <<' '<<(hidden==7?bestNext(s,method):0);
    for(int m:s.path) cout<<' '<<m;
    cout<<'\n';
}
int pick(const Cost &cost) {
    return int(min_element(cost.begin(),cost.end())-cost.begin());
}
void run(bool full) {
    const array<string,10> modes={"sound","muted","stereo","decoy","moved",
                                  "quiet","swapped","flat","grouped","groupmute"};
    Beam active,camera;
    array<Beam,10> banks;
    int game=-1,seen=0,returned=0;
    char op;
    while(cin.get(op)) {
        if(op=='Q') return;
        if(op=='N') {
            game++;seen=returned=0;
            active=camera=Beam(1);
            continue;
        }
        if(game<0) throw runtime_error("missing start");
        if(op=='V') {
            Frame image;Sound sound;
            receive(image);receive(sound);
            auto view=eye.costs(image);
            auto hearing=ear.hear(sound);
            if(!seen) {
                step(active,&view,hearing,TREE,-1);
                emit(game,"seen",active,-1,TREE);
                if(full) {
                    step(camera,&view,Audio{},TREE,-1);
                    emit(game,"vision",camera,-1,TREE);
                    int margin;
                    Board b=nearest(view,margin);
                    cout<<game<<' '<<active.front().ply<<" pixels "<<margin<<' '<<pack(b)<<'\n';
                }
            } else {
                if(seen!=8 || ++returned>4) throw runtime_error("unexpected return");
                for(size_t i=0;i<banks.size();i++) {
                    Prior method=i>=8?GROUP:i==7?FLAT:TREE;
                    step(banks[i],&view,hearing,method,-1);
                    emit(game,modes[i],banks[i],-1,method);
                }
            }
        } else if(op=='H' && !full && !returned && seen<8) {
            if(!seen) banks.fill(active);
            Sound s;
            receive(s);
            auto lift=measure(s,0),land=measure(s,N/2);
            Audio spatial{ear.costs(lift,3),ear.costs(land,3)};
            Audio stereo{ear.costs(lift,1),ear.costs(land,1)};
            array<Audio,10> sensors={spatial,Audio{},stereo};
            for(int j=3;j<=6;j++) {receive(s);sensors[j]=ear.hear(s);}
            sensors[7]=sensors[8]=spatial;
            for(size_t i=0;i<banks.size();i++) {
                Prior method=i>=8?GROUP:i==7?FLAT:TREE;
                step(banks[i],nullptr,sensors[i],method,seen);
                emit(game,modes[i],banks[i],seen,method);
            }
            cout<<game<<' '<<banks[0][0].ply<<" taps "<<pick(spatial.lift)<<' '
                <<pick(spatial.land)<<' '<<pick(stereo.lift)<<' '<<pick(stereo.land)<<'\n';
            seen++;
        } else throw runtime_error("unexpected packet type");
    }
    throw runtime_error("missing end of sensor stream");
}
} // namespace rail

int main(int argc,char **argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if(argc!=3) throw runtime_error("fit | full | gap | menus   OUTPUT");
    string mode=argv[1],out=argv[2],file=out+"/sensors.txt";
    if(mode=="fit") {rail::calibrate(file);return 0;}
    root="results/spectrum/echo";
    load("model");indexMemory();
    if(mode=="menus") {rail::menus();return 0;}
    ifstream f(file);
    int version,used;
    if(!(f>>version>>used) || version!=1) throw runtime_error("invalid sensors");
    rail::eye.read(f);rail::ear.loadFrom(f);
    ifstream policy(out+"/choice.txt");
    rail::groups.read(policy);
    if(mode!="full" && mode!="gap") throw runtime_error("unknown mode");
    rail::run(mode=="full");
}
