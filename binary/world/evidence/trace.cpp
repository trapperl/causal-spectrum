#include "../world.h"
#include "trace.h"
#include <iostream>

using S=std::string;
using Trace=world::EvidenceTrace;

int main(int argc,char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    bool verify=argc==3 && S(argv[1])=="--verify";
    if(!verify && argc!=2) throw std::invalid_argument("trace [--verify] STUDENT.csw");
    std::ifstream input(argv[argc-1],std::ios::binary);
    if(!input) throw std::runtime_error("cannot open student");
    auto model=world::Model::load(input);
    auto& d=model.student();
    constexpr char hex[]="0123456789abcdef";
    S line,id,p,q;
    unsigned n=0;
    while(std::getline(std::cin,line)) {
        std::istringstream row(line);
        if(!std::getline(row,id,'\t') || !std::getline(row,p,'\t') ||
           !std::getline(row,q,'\t') || !row.eof() || id.empty() || p.empty() || q.empty() ||
           line.find('\r')!=S::npos || line.find('\0')!=S::npos)
            throw std::invalid_argument("expected only id, passage and question");
        ++n;
        if(verify) {
            S nearest;
            std::cout<<id<<'\t'<<Trace::render(d.ask(p,q,&nearest).answer)<<'\n';
            continue;
        }
        auto t=Trace::read(d,p,q);
        std::cout<<id<<'\t'<<t.emitted<<'\t'<<Trace::render(t.old.answer)<<'\t'
                 <<t.candidate<<'\t'<<t.begin<<'\t'<<t.end<<'\t'<<t.old.score<<'\t'
                 <<t.next<<'\t'<<t.pass<<'\t';
        for(unsigned i=0;i<40;++i) std::cout<<hex[t.x[i]>>4]<<hex[t.x[i]&15];
        std::cout<<'\n';
    }
    if(!n || !std::cin.eof() || std::cin.bad() || !std::cout.flush())
        throw std::runtime_error("trace I/O failure");
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
