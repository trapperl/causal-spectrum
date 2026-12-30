#pragma once
#include "model.h"
#include "checkpoint.h"
#include <charconv>
#include <fstream>
#include <iostream>
#include <random>
#include <sys/resource.h>

namespace world::grow {
inline constexpr const char* directions=
    "world grow train OUT [PACKETS|-]\n"
    "world grow resume MODEL OUT [PACKETS|-]\n"
    "world grow resume-series MODEL OUT [PACKETS|-]\n"
    "world grow upgrade MODEL OUT\n"
    "world grow info MODEL\n"
    "world grow rule MODEL ID\n"
    "world grow score MODEL [PACKETS|-]\n"
    "world grow next MODEL R|T|I|S [PROMPT|-]\n"
    "world grow generate MODEL R|T|I|S COUNT SEED [PROMPT|-]\n"
    "Use grow/stream.py pack to frame inputs. Use --open for prompts.\n";
inline u64 natural(const std::string& s) {
    u64 n=0;
    auto end=s.data()+s.size();
    auto res=std::from_chars(s.data(),end,n);
    ensure(res.ec==std::errc{} && res.ptr==end,"invalid unsigned number");
    return n;
}
inline void cap() {
    struct rlimit lim{};
    ensure(!getrlimit(RLIMIT_AS,&lim),"cannot read address limit");
    lim.rlim_cur=std::min<rlim_t>(lim.rlim_cur,10240*MiB);
    lim.rlim_max=lim.rlim_cur;
    ensure(!setrlimit(RLIMIT_AS,&lim),"cannot set address limit");
}
using Meters=std::array<Meter,4>;
inline void report(const Meters& rows) {
    unsigned i=0;
    for(auto& r:rows) {
        std::cout<<"channel "<< "RTIS"[i++]<<" bytes "<<r.n
                 <<" mean_bits_q16 "<<(r.n?r.bits/r.n:0)
                 <<" rule_reads "<<r.uses<<" shared_reads "<<r.shared<<" recursive_reads "<<r.recursive
                 <<" cross_source_type_reads "<<r.cross<<"\n";
    }
}
inline void rule(const Model& m,u64 id) {
    ensure(id<m.graph.size(),"unknown map");
    auto& r=m.graph[id];
    std::cout<<"map "<<id<<" scope "<<r.owner<<" depth "<<r.depth
             <<" retired "<<r.retired<<" noisy "<<r.noisy
             <<" suspended "<<m.monitors[id].suspended<<" inputs";
    for(auto& f:r.input) std::cout<<" "<< "RTIS@"[f.source]<<f.index<<"/"<<unsigned(f.op);
    std::cout<<"\n";
    for(auto& cell:r.cells) {
        std::cout<<"spelling";
        for(size_t i=r.input.size();i;--i)
            std::cout<<" "<<((cell.key>>(16*(i-1)))&65535);
        std::cout<<" class "<<cell.id<<" support "<<cell.raw.total()<<" counts";
        for(unsigned b=0;b<256;++b) if(auto n=cell.raw.count(b)) std::cout<<" "<<b<<"="<<n;
        std::cout<<"\n";
    }
}
inline void info(const Model& m) {
    unsigned deep=0,depth=0,noisy=0,groups=0,pending=0,full=0;
    for(auto& r:m.graph) if(!r.retired) {
        deep+=r.depth>1;depth=std::max(depth,r.depth);noisy+=r.noisy;
        groups+=r.pooled.size()<r.cells.size();
    }
    unsigned suspended=0;
    u64 windows=0;
    for(auto& t:m.monitors) {
        suspended+=t.suspended;
        ensure(windows<=UINT64_MAX-t.windows);
        windows+=t.windows;
    }
    for(auto& s:m.slots) {pending+=bool(s.trial);full+=!m.room(s);}
    rlimit lim{};rusage rss{};
    ensure(!getrlimit(RLIMIT_AS,&lim)&&!getrusage(RUSAGE_SELF,&rss),"resource counters");
    std::cout<<"CSWORLD8 revision "<<m.revision<<" sources_started "<<m.source<<" open "<<m.open<<"\n"
             <<"versions "<<m.graph.size()<<" retired "<<m.retired<<" pooled_maps "<<groups
             <<" recursive_maps "<<deep<<" max_depth "<<depth<<" full_scopes "<<full<<"\n"
             <<"pending "<<pending<<" rejected "<<m.rejected<<" noisy_maps "<<noisy
             <<" active_panels "<<m.bank.size()<<" calibrated_panels "<<m.bank.completed
             <<" cutoff_x131072 "<<m.bank.tau2<<"\n"
             <<"monitor_windows "<<windows<<" suspended "<<suspended
             <<" rechecked_legacy_trials "<<m.restarted<<"\n"
             <<"suffixes "<<m.paths.index.size()<<" path_charge "<<m.paths.charged
             <<" graph_charge "<<m.charged<<" path_refusals "<<m.paths.refused
             <<" denied_updates "<<m.paths.deniedUpdates<<" evicted "<<m.paths.evicted
             <<" legacy_mixed_refusals "<<m.paths.legacyRefused
             <<" graph_refusals "<<m.denied<<"\n"
             <<"address_limit "<<lim.rlim_cur<<" process_peak_kib "<<rss.ru_maxrss<<"\n";
    m.bank.report(std::cout);
    std::cout<<"all_training\n";report(m.training);
    std::cout<<"v2_model\n";report(m.sinceUpgrade);
    std::cout<<"v2_raw_path\n";report(m.rawSinceUpgrade);
}
// Read the same frozen state, omitting the graph from this byte's law only.
// Feedback about the predictions matters more than how many maps exist.
inline void packets(Model& m,const std::string& file,bool learn,Meters& meters,Meters* raw=nullptr) {
    std::ifstream f;
    if(file!="-") {
        f.open(file,std::ios::binary);ensure(f.is_open(),"cannot open packet stream");
    }
    std::istream& in=file=="-"?std::cin:f;
    bool any=false;
    char tag;
    while(in.get(tag)) {
        any=true;
        if(tag=='B') {m.begin(learn);continue;}
        if(tag=='E') {m.end(learn);continue;}
        auto c=address(tag);
        ensure(m.open,"expected B before payload");
        auto stride=read<u32>(in), n=read<u32>(in);
        ensure(n && stride && n%stride==0 &&
               (c<2?stride==1:c==2?stride%3==0:stride%2==0),"bad packet");
        while(n--) {
            auto p=m.prepare(c);
            Law base;
            if(raw) base=m.paths.law(p.lane,p.path,nullptr,nullptr);
            auto b=read<u8>(in);
            if(raw) (*raw)[c].record(loss(base.mass(b)),false,false,false,false);
            m.step(p,b,stride,learn,meters[c]);
        }
    }
    ensure(any && in.eof() && !in.bad(),"empty or damaged packet stream");
}
inline void next(const Model& m,unsigned c) {
    auto p=m.prepare(c);
    std::cout<<"lane "<<p.lane<<" suffix_depth "<<p.path.used<<"\n";
    for(unsigned i=0;i<p.used;++i) {
        auto [id,ix]=p.fires[i];
        if(ix<0) continue;
        auto& r=m.graph[id];
        std::cout<<"map "<<id<<" scope "<<r.owner<<" depth "<<r.depth
                 <<" class "<<r.cells[ix].id<<" selected "
                 <<(int(id)==p.selected[0]||int(id)==p.selected[1])<<" inputs";
        for(auto& f:r.input)
            std::cout<<" "<< "RTIS@"[f.source]<<f.index<<"/"<<unsigned(f.op);
        std::cout<<"\n";
    }
    auto q=p.law.dist();
    for(unsigned b=0;b<256;++b) std::cout<<"byte "<<b<<" "<<q[b]<<"\n";
}
inline int command(int argc,char** argv) {
    if(!argc || std::string(argv[0])=="help") {std::cout<<directions;return argc?0:2;}
    std::string op=argv[0];
    bool train=op=="train",series=op=="resume-series",resume=op=="resume"||series;
    bool generate=op=="generate",upgrade=op=="upgrade";
    int need=op=="info"||train||op=="score"?2:resume||upgrade||op=="next"||op=="rule"?3:generate?5:0;
    ensure(need && argc>=need && argc<=need+(op!="info" && op!="rule" && !upgrade),directions);
    cap();
    Model m;
    if(!train) loadFile(argv[1],[&](std::istream& in,unsigned rev){m.load(in,rev);});
    auto file=argc==need?"-":argv[need];
    if(train || resume || upgrade) {
        if(series) m.newSeries();
        if(!upgrade) packets(m,file,true,m.training);
        m.revision=2;
        saveFile(argv[need-1],[&](std::ostream& o){m.save(o);});
        info(m);
    } else if(op=="info") info(m);
    else if(op=="rule") rule(m,natural(argv[2]));
    else {
        Meters reads{},raw{};
        if(op=="score") {
            packets(m,file,false,reads,&raw);
            std::cout<<"model\n";report(reads);
            std::cout<<"raw_path\n";report(raw);
        }
        else {
            if(argc!=need) packets(m,file,false,reads);
            ensure(std::string(argv[2]).size()==1,directions);
            auto c=address(argv[2][0]);
            if(!m.open) {
                ensure(argc==need,"prompt closed its source, use pack --open");
                m.begin(false);
            }
            if(generate) {
                auto n=natural(argv[3]);
                std::mt19937_64 rng(natural(argv[4]));
                while(n--) {
                    auto p=m.prepare(c);
                    auto b=p.law.draw(u32(rng()&(UNIT-1)));
                    m.step(p,b,1,false,reads[c]);
                    std::cout.put(char(b));
                }
            } else next(m,c);
        }
    }
    std::cout.flush();ensure(bool(std::cout),"grow output failed");
    return 0;
}
} // namespace world::grow
