// Build with g++ -std=c++17 -O3 -mgeneral-regs-only.
#define ECHO_LIBRARY
#include "echo.cpp"
#include "rail_choice.h"
using namespace railchoice;
using Evidence=array<vector<Law>,NV>;

void collect(Evidence &rows,const string &path) {
    ifstream f(path);
    Sample s,next;
    if(!readSample(f,s)) throw runtime_error("no observations");
    int n=0,offers=0;
    for(;;){
        bool more=readSample(f,next);
        int observed=(!more || next.ply==0)?3:(dest(next.action)==dest(s.action)?1:2);
        for(int move:s.moves){
            Board b;
            Keys keys=contexts(describe(s,move,b));
            for(int i=0;i<NV;i++){
                auto &table=rows[i];
                int k=keys[i];
                if(k>=int(table.size())) table.resize(k+1);
                table[k][move==s.action ? observed:0]++;
            }
            if(++offers>5807366) throw runtime_error("extra offers");
        }
        n++;
        if(!more) break;
        swap(s,next);
    }
    if(!f.eof() || n!=196121 || offers!=5807366) throw runtime_error("training stream mismatch");
}

void compile(const Evidence &rows,const string &path) {
    ofstream f(path);
    f<<1<<' '<<NV<<'\n';
    int seen=0,distinct=0;
    for(auto &view:rows){
        vector<array<int,3>> keys;
        vector<Law> laws;
        map<Law,int> ids;
        int last=-1;
        for(int k=0;k<int(view.size());k++){
            Law row=view[k];
            int scale=0;
            for(int x:row) scale=gcd(scale,x);
            if(!scale) continue;
            for(int &x:row) x/=scale;
            auto [it,fresh]=ids.emplace(row,int(ids.size()));
            if(fresh) laws.push_back(row);
            keys.push_back({k-last,fresh?0:it->second+1,scale});
            last=k;
        }
        seen+=int(keys.size());distinct+=int(laws.size());
        f<<keys.size()<<' '<<laws.size()<<'\n';
        for(auto &law:laws) f<<law[0]<<' '<<law[1]<<' '<<law[2]<<' '<<law[3]<<'\n';
        for(auto &k:keys) f<<k[0]<<' '<<k[1]<<' '<<k[2]<<'\n';
    }
    f.close();
    if(!f) throw runtime_error("write failed");
    cerr<<seen<<" contexts, "<<distinct<<" different laws within projections\n";
}
void verify(const Evidence &rows,const Policy &model) {
    int shared=0,mixed=0;
    for(int i=0;i<NV;i++){
        auto &view=model.views[i];
        if(view.keys.size()!=rows[i].size()) throw runtime_error("length mismatch");
        for(int k=0;k<int(rows[i].size());k++){
            auto [id,g]=view.keys[k];
            auto &entry=view.laws[id];
            for(int y=0;y<4;y++)
                if(rows[i][k][y]!=g*entry.counts[y]) throw runtime_error("evidence mismatch");
            if(g && entry.support>g){
                shared++;
                mixed+=entry.counts[0] && (entry.counts[1] || entry.counts[2] || entry.counts[3]);
            }
        }
    }
    cerr<<"all counts reconstructed, "<<shared<<" pooled, "<<mixed<<" mixed pooled\n";
}

void answer(const Policy &policy) {
    char command;
    State s;
    while(cin>>command){
        if(command=='Q') return;
        if(command!='P' && command!='U' && command!='W' && command!='V' && command!='D')
            throw runtime_error("query type");
        cin>>s.side>>s.ply>>s.last;
        for(int &v:s.b) cin>>v;
        int n;
        if(!(cin>>n) || n<1 || n>256) throw runtime_error("bad menu");
        Ranking scores;
        for(int j=0;j<n;j++){
            int m;cin>>m;
            Board q;
            Record r=describe(s,m,q);
            int score=command=='D'?logScore(predict(MOVE,r)):policy.score(r,command=='P'||command=='W');
            if(command!='W' && command!='V') score+=2*value(q,s.side);
            scores.emplace_back(-score,m);
        }
        sort(scores.begin(),scores.end());
        for(int j=0;j<n;j++) cout<<(j?" ":"")<<scores[j].second;
        cout<<endl;
    }
    throw runtime_error("missing end");
}

int main(int argc,char **argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if(argc<3) throw runtime_error("fit|check OUT TRAIN [ECHO] or score OUT");
    string mode=argv[1],path=string(argv[2])+"/choice.txt";
    root=argc>4?argv[4]:"results/spectrum/echo";
    load("model");
    indexMemory();
    Policy policy;
    Evidence rows;
    if(mode=="fit" || mode=="check"){
        if(argc<4) throw runtime_error("training stream required");
        collect(rows,argv[3]);
        if(mode=="fit") compile(rows,path);
    }
    ifstream f(path);
    policy.read(f);
    if(mode=="score") answer(policy);
    else if(mode=="fit" || mode=="check") verify(rows,policy);
    else throw runtime_error("invalid mode");
}
