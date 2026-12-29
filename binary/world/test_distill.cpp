#include "world.h"
#include <iostream>
#include <memory>
#include <cassert>
namespace {
using S=std::string;
using world::Model;
S image(const Model& m) {
    std::ostringstream data;
    m.save(data);
    return data.str();
}
void rejects(const S& cases,const S& codes="") {
    try {
        std::istringstream input(cases),bits(codes);
        world::Distilled::fit(input,codes.empty()?nullptr:&bits);
        assert(false);
    } catch(const std::exception&) {}
}
}
int main() {
    auto base=std::make_unique<Model>();
    base->teach("Ava owns a pen.","Who owns a pen?","Ava");
    auto orig=image(*base);
    auto law=base->forecast();
    S demos,code="repairs\t"+S(64,'a')+"\n";
    for(unsigned i=0;i<520;++i) {
        S w="N"+std::to_string(i);
        bool null=i%3==0;
        demos+=std::to_string(i)+"\t"+w+" repairs the small radio.\tWho repairs the "+
             (null?"boat":"radio")+"?\t"+(null?"-":w)+"\n";
    }
    demos+="unused\tAva eats.\tWho eats?\t!\n";
    std::istringstream src(demos),bits(code);
    base->distill(src,&bits);
    assert(base->student().examples()==520);
    assert(base->student().stats().find("rejected=1")!=S::npos);
    assert(base->student().stats().find("codes=1")!=S::npos);
    assert(base->student().stats().find("gate_nodes=0")==S::npos);
    assert(base->forecast()==law);
    S doc="X931 repairs the small radio.",q="Who repairs the radio?";
    assert(base->ask(doc,q).answer=="X931");
    assert(base->ask(doc,"Who repairs the boat?").answer=="UNKNOWN");
    assert(base->ask("Ava owns a pen.","Who owns a pen?",true).answer=="Ava");
    assert(base->ask("Ava owns a pen.","Who owns a pen?").answer=="Ava");
    S bytes=image(*base);
    assert(bytes.substr(0,8)=="CSWORLD7");
    std::istringstream stream(bytes);
    auto restored=std::make_unique<Model>(Model::load(stream));
    assert(restored->ask(doc,q).answer=="X931" && image(*restored)==bytes);
    restored->removeStudent();
    assert(image(*restored)==orig);
    base->boundary();
    for(auto c:doc) base->learn(c);
    assert(base->ask("-",q).answer=="X931");
    for(auto bad:{bytes.substr(0,bytes.size()-60),bytes+"x"}) {
        std::istringstream input(bad);
        try { Model::load(input); assert(false); } catch(const std::runtime_error&) {}
    }
    rejects("i\tfoo\tq\t-\n");
    rejects("i\tfoo\tq\tbar\n");
    rejects("i\tfoo\tq\tfoo\textra\n");
    rejects("i\tfoo\tq\tfoo\ni\tbar\tq\tbar\n");
    rejects("i\tfoo\tq\tfoo\n","foo\t0\n");
    rejects("i\tfoo\tq\tfoo\n","foo\t"+S(64,'z')+"\n");
    rejects("i\tfoo\tq\tfoo\n",code);
    std::cout<<"distillation checks passed\n";
}
