#include "world.h"
#include <cassert>
#include <iostream>
#include <sstream>
using namespace world;

static std::string bytes(const Model& m) {
    std::ostringstream out;
    m.save(out);
    return out.str();
}
static Model clone(const std::string& s) {
    std::istringstream in(s);
    return Model::load(in);
}
int main() {
    Model m;
    for(unsigned i=0;i<100;++i) m.learn(uint8_t(i));
    auto v5=bytes(m);
    assert(v5.substr(0,8)=="CSWORLD5");
    assert(m.ask("Jo owns a pen.","What does Jo own?").answer=="UNKNOWN");
    auto other=clone(v5);
    const std::string story="The jar is red. Ara carries a jar.";
    const std::string q="What color is the item Ara carries?";
    m.teach(story,q,"red");
    for(auto c:story+"\nQ: "+q+"\nA: red\n\n") other.learn(uint8_t(c));
    assert(m.observations()==other.observations() && m.forecast()==other.forecast());
    auto snap=bytes(m);
    assert(snap.substr(0,8)=="CSWORLD6" && bytes(clone(snap))==snap);
    auto resumed=clone(snap);
    for(auto* model:{&m,&resumed}) {
        model->teach("Ava owns a drum.","Who owns the drum?","Ava");
        model->teach("Bo owns a violin. The violin is gray.","Describe what Bo owns.",
                     "Bo owns the gray violin.");
    }
    assert(bytes(m)==bytes(resumed));
    auto before=bytes(m);
    auto a=m.ask("The horn is white. Eli owns a horn. The drum is red.",
                 "What color is the item Eli owns?");
    assert(a.answer=="white");
    assert(m.ask("Eli owns a horn. The horn is blue.","What color is the item Eli owns?").answer=="blue");
    assert(m.ask("Eli owns a horn. The drum is blue.","What color is the item Eli owns?").answer=="UNKNOWN");
    assert(m.ask("Mio zorps a bell. Ara zorps a book.","Who zorps the bell?").answer=="Mio");
    assert(m.ask("Eli owns a horn. The horn is blue.","Describe what Eli owns.").answer==
           "Eli owns the blue horn.");
    assert(m.ask("Mio owns a pen.","Who owns the bell?").answer=="UNKNOWN");
    assert(bytes(m)==before);
    m.boundary();
    for(auto c:std::string("Eli owns a horn. The horn is blue.")) m.learn(uint8_t(c));
    assert(m.ask("-","Describe what Eli owns.").answer=="Eli owns the blue horn.");
    auto trained=clone(bytes(m));
    assert(trained.ask("-","Describe what Eli owns.").answer=="Eli owns the blue horn.");
    Reader reader;
    for(int j=0;j<24;++j)
        reader.teach("Rain fell last night. Ana repaired the blue bicycle.",
                     "Who repaired the blue bicycle?","Ana");
    auto read=reader.readSpan("Sun shone all day. Jae repaired the blue bicycle.",
                              "Who repaired the blue bicycle?");
    assert(read.phrase=="Jae");
    std::ostringstream saved;
    reader.save(saved);
    std::istringstream input(saved.str());
    auto copy=Reader::load(input,24);
    assert(copy.readSpan("Sun shone all day. Jae repaired the blue bicycle.",
                         "Who repaired the blue bicycle?").phrase==read.phrase);
    for(auto& bad:{snap+"x",snap.substr(0,snap.size()-6)}) {
        bool rejected=false;
        try {clone(bad);} catch(const std::runtime_error&) { rejected=true; }
        assert(rejected);
    }
    std::cout<<"language checks passed\n";
}
