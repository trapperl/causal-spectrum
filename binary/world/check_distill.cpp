// Matched control. Fit the same learner with its three shared-context
// columns fixed at zero. Only read predictions after fitting the control.
#include "distilled.h"
#include <iostream>
int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("check_distill fit.tsv questions.tsv predictions.tsv");
    std::ifstream in(argv[1]);
    auto model=world::Distilled::fit(in,nullptr,false);
    std::ifstream queries(argv[2]),prior(argv[3]);
    std::string line,row,id,p,q;
    if(!std::getline(prior,line) || line!="id\tstudent\tv6\tnearest")
        throw std::runtime_error("expected single model predictions");
    std::cout<<line<<"\tno_walk\n";
    while(std::getline(queries,line)) {
        std::istringstream s(line);
        if(!std::getline(s,id,'\t') || !std::getline(s,p,'\t') || !std::getline(s,q,'\t') ||
           !s.eof() || !std::getline(prior,row) || row.substr(0,row.find('\t'))!=id)
            throw std::runtime_error("misaligned predictions");
        auto a=model.ask(p,q).answer;
        std::cout<<row<<'\t'<<(a=="UNKNOWN"?"-":a)<<'\n';
    }
    if(!queries.eof() || queries.bad() || std::getline(prior,row) || !prior.eof() || !std::cout.flush())
        throw std::runtime_error("invalid inputs");
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
