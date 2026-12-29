#include "trace.h"
#include <cassert>
#include <iostream>

using S=std::string;
using D=world::Distilled;
using Trace=world::EvidenceTrace;
static S bytes(const D& d) {
    std::ostringstream out;
    d.save(out);
    return out.str();
}

static void observations() {
    // One label. All singletons tie for first, all two-token spans tie
    // for second. This makes the chosen winner and runner-up exact.
    std::istringstream src("i\tX\tz\tX\n");
    auto d=D::fit(src);
    auto before=bytes(d);
    auto t=Trace::read(d,"(Ava!).   ava?","Who?");
    assert(t.emitted && t.candidate=="Ava" && t.begin==1 && t.end==4);
    assert(t.old.score==131072 && t.next==131072 && t.pass==65536);
    assert(t.x[12]==255 && t.x[13]==0 && t.x[16]==255 && t.x[17]==128);
    // Either occurrence in its own sentence still gives the same spelling.
    for(unsigned i:{24,28}) {
        assert(t.x[i] && t.x[i+1] && t.x[i+2]==255 && t.x[i+3]==255);
    }
    for(unsigned i=32;i<t.x.size();++i) assert(!t.x[i]);

    t=Trace::read(d,"Éva ! cat. , Dog cat.","Éva CAT cat Dog Where?");
    // Four distinct equally rare words. Standalone ! did not end a sentence.
    assert(t.end==S("Éva").size() && t.x[17]==255);
    assert(t.x[18]==191 && t.x[19]==127 && t.x[20]==63 && t.x[21]==127);
    assert(t.x[22]==1 && t.x[23]==17);
    assert(t.x[24] && t.x[25] && t.x[28] && !t.x[29]);
    assert(t.x[32] && t.x[33] && t.x[36] && t.x[37]);

    t=Trace::read(d,"Ava Ava.","AVA! Ava. ava");
    // The entire question disappears when all matching spellings are deleted.
    assert(t.x[18]==255 && t.x[20]==255 && t.x[21]==0);
    assert(t.x[24]==1 && t.x[25]==1);
    for(unsigned i=28;i<t.x.size();++i) assert(!t.x[i]);
    t=Trace::read(d,"X","X x Q");
    assert(t.x[18]==255*16/33 && t.x[20]==0 && t.x[17]==0 && t.next==0);

    t=Trace::read(d,"UNKNOWN","Q");
    assert(t.emitted && t.candidate=="UNKNOWN" && Trace::render(t.old.answer)=="-");
    t=Trace::read(d,"the","Q");
    assert(t.emitted && Trace::render(t.old.answer)=="the");
    for(auto z:{Trace::read(d,"...","Q"),Trace::read(d,"Ava","--")}) {
        assert(!z.emitted && !z.old.score && z.candidate=="-" && !z.begin && !z.end);
        for(unsigned i=17;i<z.x.size();++i) assert(!z.x[i]);
    }
    assert(bytes(d)==before);
}

static void frozenGate() {
    std::ostringstream src;
    for(unsigned i=0;i<520;++i) {
        S w="N"+std::to_string(i);
        bool blank=i%3==0;
        src<<i<<'\t'<<w<<" repairs the small radio.\tWho repairs the "
           <<(blank?"boat":"radio")<<"?\t"<<(blank?"-":w)<<'\n';
    }
    std::istringstream rows(src.str()),bits("repairs\t"+S(64,'a')+"\n");
    auto d=D::fit(rows,&bits);
    S p="X931 repairs the small radio.";
    auto before=bytes(d);
    for(bool emit:{true,false}) {
        S q=emit?"Who repairs the radio?":"Who repairs the boat?";
        auto old=d.ask(p,q);
        auto t=Trace::read(d,p,q);
        auto after=d.ask(p,q);
        assert(emit==t.emitted && emit==(t.pass>=32768) && t.old.score>0);
        assert(t.candidate==p.substr(t.begin,t.end-t.begin));
        assert(t.old.answer==(emit?t.candidate:"UNKNOWN"));
        assert(old.answer==after.answer && old.score==after.score && old.proof==after.proof);
        assert(bytes(d)==before);
    }
}

static void acrossSentences() {
    std::ostringstream src;
    for(unsigned i=0;i<256;++i) src<<i<<"\tOne. Two\tWho?\tOne. Two\n";
    std::istringstream rows(src.str());
    auto d=D::fit(rows);
    auto t=Trace::read(d,"One. Two. Three.","Who?");
    assert(t.emitted && t.candidate=="One. Two" && t.begin==0 && t.end==8);
    // The block has to contain both sentences. Deletion leaves only Three.
    assert(t.x[24] && t.x[25] && t.x[28] && !t.x[29] && t.x[31]==255);
}

int main() {
    observations();
    acrossSentences();
    frozenGate();
    std::cout<<"trace checks passed\n";
}
