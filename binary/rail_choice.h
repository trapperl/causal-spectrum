#pragma once
// Include after echo.cpp. Same predicted board and decision inputs as Echo.
// The four counts record a passed-over candidate, a choice followed by a
// recapture at its destination, another reply, or the end of the record.
namespace railchoice {
constexpr int NV=13;
using Law=std::array<int,4>;
using Keys=std::array<int,NV>;
inline Keys contexts(const Record &r) {
    const auto &x=r.x;
    int a=x[16], v=x[17], check=x[27], reply=x[0]==0;
    // Fixed projections of the same 40 candidate bytes. Adjacent projections
    // measure the extra evidence for a distinction given the coarser context.
    int land=x[19] ? (x[21] ? 1+x[31] : 3) : 0;
    int start=x[23] ? (x[25] ? 1+x[32] : 3) : 0;
    int phase=(x[5]>=12)+(x[5]>=32)+(x[5]>=72);
    int special=x[13] ? x[13] : (x[37]>0);
    int base=(a*7+v)*4+land;
    int move=(base*4+check)*6+special;
    int kind=(v>0)*2+(check>0);
    int simple=(a*4+land)*4+kind;
    int rel=(x[35]<7?0:x[35]==7?1:2);
    int history=(base*2+(check>0))*2+x[32];
    int tactic=(simple*2+x[32])*3+rel;
    int placement=simple*4+phase;
    int loc=(x[7]*8+x[6])*64+x[9]*8+x[8];
    int path=(a*4+phase)*2+(kind>0||land>=2||x[32]);
    int attack=x[20]<a?0:x[20]==a?1:2;
    return {move,move*4+start,
            history,history*2+reply,
            tactic,tactic*6+x[36],
            placement,placement*64+x[9]*8+x[8],
            path,path*4096+loc,
            (history*3+attack)*3+(x[19]<x[21]?0:x[19]==x[21]?1:2),
            simple,(simple*8+x[30])*4+x[11]};
}

struct Member {int cls,scale;};
struct Distribution {Law counts; int support;};
struct View {
    std::vector<Member> keys;
    std::vector<Distribution> laws;
    int estimate(int key,int prior,int strength,bool pooled) const {
        if(key>=int(keys.size()) || !keys[key].scale) return prior;
        auto [id,k]=keys[key];
        const auto &[row,total]=laws[id];
        // Counts with the same law are observationally exchangeable. Borrow
        // at most one extra copy of the local evidence, regardless of class
        // population. The unpooled control uses exactly the original counts.
        if(pooled) k=std::min(2*k,total);
        int h=(row[1]+row[2]+row[3])*k,n=h+row[0]*k;
        return int((I(h)*SCALE+I(prior)*strength)/(n+strength));
    }
};

struct Policy {
    std::array<View,NV> views;
    int score(const Record &r,bool pooled=true) const {
        auto keys=contexts(r);
        auto p=[&](int t,int prior,int strength){
            return views[t].estimate(keys[t],prior,strength,pooled);
        };
        int core=p(0,2048,16);
        int initial=p(1,core,32);
        // Add conditional log-rate differences on Echo's 256-unit scale.
        // Each new measurement shrinks to the rate without that distinction.
        constexpr int prior[]={8,12,24,16,16,24};
        constexpr int parent[]={2,4,6,8,2,11}, child[]={3,5,7,9,10,12};
        constexpr int weight[]={6,7,3,3,7,2};
        int adjust=0;
        for(int k=0;k<6;k++){
            int base=p(parent[k],2048,16);
            int detail=p(child[k],base,prior[k]);
            adjust+=weight[k]*(logScore(detail)-logScore(base));
        }
        return std::clamp(logScore(initial)+adjust/8,0,4096);
    }
    void read(std::istream &f) {
        int version,nv;
        if(!(f>>version>>nv) || version!=1 || nv!=NV) throw std::runtime_error("bad choice checkpoint");
        for(auto &view:views){
            int n,m;
            if(!(f>>n>>m) || n<=0 || m<=0 || m>n || n>500000) throw std::runtime_error("invalid choice dimensions");
            view.laws.clear();view.keys.clear();
            for(int j=0;j<m;j++){
                Law primitive{};
                int d=0;
                for(int &v:primitive) {
                    if(!(f>>v) || v<0 || v>6000000) throw std::runtime_error("invalid choice count");
                    d=std::gcd(d,v);
                }
                if(d!=1) throw std::runtime_error("nonprimitive choice row");
                view.laws.push_back({primitive,0});
            }
            int key=-1,seen=0;
            for(int j=0;j<n;j++){
                int gap,id,g;
                if(!(f>>gap>>id>>g) || gap<1 || gap>500000-key || id<0 || id>seen || g<1 || g>6000000)
                    throw std::runtime_error("invalid choice address");
                // Zero introduces the next primitive law. Positive references
                // are one-based and must point into the previously used set.
                if(id==0) id=seen++;
                else id--;
                if(id>=m) throw std::runtime_error("missing law");
                key+=gap;
                view.keys.resize(key+1);
                view.keys[key]={id,g};
                auto &entry=view.laws[id];
                entry.support+=g;
                if(I(entry.support)*std::accumulate(entry.counts.begin(),entry.counts.end(),I(0))>6000000)
                    throw std::runtime_error("invalid choice support");
            }
            if(seen!=m) throw std::runtime_error("orphan law");
        }
    }
};
}
