// Public development fixtures only. No pilot keys, manifest or run outputs.
#include "swap162.h"
#include <iostream>
#include <stdexcept>

using namespace s162;
namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("162 preflight");
}

// The only input to this lamp is pin 9. All ten pins tie at frequency one.
// Taking the first eight pins therefore gives inconsistent projected answers.
void decoy() {
    Tape t{64,1,{}};
    for (int i=0; i<4; ++i) {
        Record f{};
        f.pins[0][0] = uint64_t(i==3)<<9;
        f.pins[1][0] = f.pins[0][0] ^ (1u<<9) ^ (7u<<(3*(i%3)));
        f.lamps[0][0] = i==3;
        f.lamps[1][0] = i!=3;
        t.rows.push_back(f);
    }
    auto guess=learn(t,4,true);
    check(guess.conflict && guess.scopes.at(0).witnesses.empty() && guess.parts.empty());
    auto cautious=learn(t,4,false);
    check(!cautious.conflict && cautious.stats.empty() && cautious.parts.empty());
}
} // namespace

int main() {
    decoy();
    for (int v=0; v<4; ++v) {
        Tape t;
        Truth g;
        generate(t,g,128,v,{31,37,41,43,47});
        auto short_tape=learn(t,8,false);
        check(!verify(t,g,short_tape).at("scopes") && compile_decoder(t.d,short_tape).empty());
        auto r=learn(t,24576,false);
        check(verify(t,g,r).at("complete"));
        auto control=controls(t,g,53);
        auto decoder=check_decoder(t,g,r,compile_decoder(t.d,r),59);
        auto reject=[&](const char* reason) {
            try { verify(t,g,r); }
            catch (const std::runtime_error& e) {
                if (std::string(e.what())==reason) return;
                throw;
            }
            throw std::runtime_error("tamper accepted");
        };
        if (v==0) {
            auto& ids=r.scopes.at(0).witnesses.at(0);
            ids[1]=ids[0];
            reject("evidence support certificate");
        } else if (v==1) {
            check(control.at("one_exception_unsafe")==32 && decoder.at("forced_B")==32);
            r.parts.at(0).why.at(0).mode=4;
            reject("evidence separating witness");
        } else if (v==2) {
            check(r.parts.empty());
            ++r.stats.at(0).same;
            reject("evidence mask counts");
        } else {
            check(control.at("missing_unsafe_alt")==2 && decoder.at("hole_refusals")==1);
            for (auto& p : r.parts) for (auto& x : p.relation) if (x==2) x=1;
            reject("unsafe resolution of hidden comparison");
        }
    }
    std::cout<<"162 preflight passed\n";
}
