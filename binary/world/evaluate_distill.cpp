#include "world.h"
#include <iostream>
#include <memory>

using S=std::string;
static S output(S s) {
    if(s.empty() || s=="UNKNOWN") return "-";
    for(auto& c:s) if(c=='\t' || c=='\n' || c=='\r') c=' ';
    return s;
}
int main(int argc,char** argv) try {
    bool one=argc==4 && S(argv[1])=="--single";
    if(!one && argc!=6)
        throw std::runtime_error("evaluate_distill [--single STUDENT | STUDENT SURFACE HUMAN NO_WALK] questions.tsv");
    auto student=world::Model::open(argv[one?2:1]);
    std::unique_ptr<world::Model> surface,human,noWalk;
    if(!one) {
        surface=std::make_unique<world::Model>(world::Model::open(argv[2]));
        human=std::make_unique<world::Model>(world::Model::open(argv[3]));
        noWalk=std::make_unique<world::Model>(world::Model::open(argv[4]));
        for(auto* m:{surface.get(),human.get(),noWalk.get()})
            if(m->student().examples()!=student.student().examples())
                throw std::runtime_error("unequal training sizes");
    }
    std::ifstream input(argv[argc-1]);
    if(!input) throw std::runtime_error("missing questions");
    std::cout<<(one?"id\tstudent\tv6\tnearest\n":"id\tstudent\tsurface\thuman\tno_walk\tv6\tnearest\n");
    S line,id,p,q;
    unsigned n=0,limited=0;
    while(std::getline(input,line)) {
        std::istringstream row(line);
        if(!std::getline(row,id,'\t') || !std::getline(row,p,'\t') || !std::getline(row,q,'\t')
           || !row.eof() || id.empty() || p.empty() || q.empty())
            throw std::runtime_error("expected id, passage and question only");
        S nearest,prior;
        auto a=student.student().ask(p,q,&nearest);
        // Score a V6 input-limit refusal as abstention. Never omit the row.
        try {prior=student.english().ask(p,q).answer;}
        catch(const std::length_error&) {++limited;}
        std::cout<<id<<'\t'<<output(a.answer);
        if(!one) for(auto* m:{surface.get(),human.get(),noWalk.get()})
            std::cout<<'\t'<<output(m->student().ask(p,q).answer);
        std::cout<<'\t'<<output(prior)<<'\t'<<output(nearest)<<'\n';
        ++n;
    }
    if(!n || !input.eof() || input.bad() || !std::cout.flush())
        throw std::runtime_error("evaluation I/O failure");
    std::cerr<<"queries="<<n<<" v6_input_limit="<<limited<<"\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";return 1;
}
