#include "metric.h"
#include <cassert>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

using world::jepa::Paired;
using Fields=std::map<std::string,int64_t>;
static Fields report(const Paired& p,bool c=true,bool r=true) {
    std::ostringstream out;
    p.report(out,c,r);
    assert(out.str().find('\n')==std::string::npos);
    std::istringstream in(out.str());
    Fields fields;
    std::string key;
    while(in>>key) {
        int64_t x;
        if(!(in>>x) || !fields.emplace(key,x).second)
            throw std::runtime_error("malformed report");
    }
    return fields;
}
int main() {
    Paired ties;
    auto m=report(ties);
    assert(m.size()==1 && m.at("groups")==0);
    ties.add(2,2,2);
    m=report(ties);
    assert(m.size()==6 && m.at("learned_ppm")==500000 &&
           !m.count("learned_lo_ppm") && m.at("learned_minus_raw_ppm")==0);
    ties.add(2,2,2);
    m=report(ties,false,false);
    assert(m.size()==4 && m.at("learned_lo_ppm")==500000 &&
           m.at("learned_hi_ppm")==500000);
    Paired all;
    for(int i=0;i<200;++i) all.add(4,0,4);
    m=report(all,true,false);
    assert(m.size()==10 && m.at("learned_lo_ppm")==1000000 &&
           m.at("learned_minus_carry_hi_ppm")==1000000 &&
           m.at("carry_hi_ppm")==0 && !m.count("raw_ppm"));
    try {all.add(4,4,4);assert(false);}
    catch(const std::length_error&) {}
    Paired mixed;
    for(int j=1;j<=3;++j) mixed.add(j,j+1,2);
    m=report(mixed);
    // The individual means vary. Their paired difference is constant.
    assert(m.at("learned_minus_carry_ppm")==-250000 &&
           m.at("learned_minus_carry_lo_ppm")==-250000 &&
           m.at("learned_minus_carry_hi_ppm")==-250000);
    // Exact half-width is 490000/sqrt(3) = 282901.6319... ppm.
    assert(m.at("learned_lo_ppm")==217098 && m.at("learned_hi_ppm")==782902 &&
           m.at("learned_minus_raw_lo_ppm")==-282902 &&
           m.at("learned_minus_raw_hi_ppm")==282902);
    Paired extreme;
    for(int j=0;j<100;++j) {extreme.add(4,0,0);extreme.add(0,0,4);}
    m=report(extreme,false,true);
    assert(m.size()==10 && !m.count("carry_ppm") &&
           m.at("learned_minus_raw_lo_ppm")==-138941 &&
           m.at("learned_minus_raw_hi_ppm")==138941);
    Paired edges;
    try {edges.add(5,0,0);assert(false);}
    catch(const std::out_of_range&) {}
    edges.add(0,4,0);edges.add(4,0,0);
    m=report(edges);
    assert(m.at("learned_lo_ppm")==0 && m.at("learned_hi_ppm")==1000000 &&
           m.at("learned_minus_carry_lo_ppm")==-1000000 &&
           m.at("learned_minus_carry_hi_ppm")==1000000);
    std::cout<<"source-paired intervals passed\n";
}
