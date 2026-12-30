#pragma once
#include "compare.h"
#include "../grow/command.h"
#include <fstream>
#include <iostream>

namespace world::jepa {
inline constexpr const char* usage=
    "world jepa fit OUT PACKETS\n"
    "world jepa resume IN OUT PACKETS\n"
    "world jepa info MODEL\n"
    "world jepa forecast MODEL T|I|S PROMPT\n"
    "world jepa bytes MODEL T|I|S PHASE PROMPT\n"
    "world jepa compare MODEL PACKETS [CSWORLD8]\n";
inline int command(int argc,char** argv) {
    if(!argc || std::string(argv[0])=="help") {std::cout<<usage;return argc?0:2;}
    std::string op=argv[0];
    bool fit=op=="fit",resume=op=="resume",assign=op=="compare";
    int n=op=="info"?2:fit||assign?3:resume||op=="forecast"?4:op=="bytes"?5:0;
    if(!n || argc<n || argc>n+assign) throw std::invalid_argument(usage);
    grow::cap();
    auto state=std::make_unique<Joint>();
    auto& m=*state;
    if(!fit) m.load(argv[1]);
    if(op=="info") m.info(std::cout);
    else {
        std::ifstream file;
        if(std::string(argv[n-1])!="-") {
            file.open(argv[n-1],std::ios::binary);require(file.is_open());
        }
        std::istream& in=file.is_open()?file:static_cast<std::istream&>(std::cin);
        if(fit || resume) {
            if(fit) m.fit(in);else m.train(in);
            m.save(argv[n-2]);m.info(std::cout);
        } else if(assign) {
            std::unique_ptr<grow::Model> ref;
            if(argc>n) {
                ref=std::make_unique<grow::Model>();
                grow::loadFile(argv[n],[&](std::istream& src,unsigned version){
                    require(version==1);ref->load(src,version);
                });
                require(ref->source==m.records && !ref->open);
            }
            compare(m,in,ref.get(),std::cout);
        } else {
            std::string sensor=argv[2];
            auto pos=std::string("TIS").find(sensor);
            require(sensor.size()==1 && pos<3);
            auto k=unsigned(pos);
            auto q=m.forecast(k,in);
            if(op=="bytes") {
                auto p=grow::natural(argv[3]);require(p<phases[k]);
                auto law=m.decoder.law(k,unsigned(p),q);
                for(unsigned i=0;i<256;++i) std::cout<<"byte "<<i<<" "<<law[i]<<"\n";
            } else for(unsigned i=0;i<dims;++i) std::cout<<"feature "<<i<<" "<<q[i]<<"\n";
        }
    }
    std::cout.flush();require(bool(std::cout));
    return 0;
}
} // namespace world::jepa
