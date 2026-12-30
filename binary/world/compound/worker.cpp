// A separate learner process. No label or generator file input.
#include "learner.h"
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>

using namespace compound;
namespace {
std::istringstream line() {
    std::string s;
    require(bool(std::getline(std::cin,s)) && s.size()<1024);
    return std::istringstream(s);
}
void finish(std::istream& in) { in>>std::ws; require(in.eof()); }
unsigned digit(char c) {
    if(c>='0' && c<='9') return unsigned(c-'0');
    require(c>='a' && c<='f');
    return unsigned(c-'a'+10);
}
uint8_t byteAt(const std::string& s,unsigned i) {
    return uint8_t(16*digit(s.at(2*i))+digit(s.at(2*i+1)));
}
struct Input {
    Cue cue;
    unsigned gap;
    explicit Input(std::istream& in) {
        std::string hex;
        require(bool(in>>hex>>gap) && hex.size()==inputs*2 && gap<=4096);
        for(unsigned i=0;i<inputs;++i) cue[i]=byteAt(hex,i);
    }
};
unsigned address(std::istream& in) {
    unsigned action,ch;
    require(bool(in>>action>>ch) && action<256 && ch<3);
    finish(in);
    return 3*action+ch;
}
Rows batch(const Model& model,unsigned& addr) {
    Rows x;
    for(unsigned i=0;i<block;++i) {
        auto in=line();
        Input input(in);
        auto m=model.observe(input.cue);
        m.advance(input.gap,model.mode==Mode::Expire);
        auto a=address(in);
        if(!i) addr=a;
        require(a==addr);
        x.push_back(m.v);
    }
    return x;
}
Labels answers() {
    std::cout<<"READY"<<std::endl;
    auto in=line();
    std::string s;
    require(bool(in>>s) && s.size()==2*block);
    finish(in);
    Labels y;
    for(unsigned i=0;i<block;++i) y.push_back(byteAt(s,i));
    return y;
}
// A coherent ID permutation should have no effect, unlike breaking links.
void renameRoles(Model& m) {
    for(auto& n:m.nodes) {
        auto& r=n.rule;
        std::reverse(r.roles.begin(),r.roles.end());
        for(auto& s:r.spell) {
            s.role=Id(r.roles.size()-1-s.role);
            for(size_t j=0;j<r.fields.size();++j) if(r.fields[j]>=inputs) {
                auto nr=m.nodes.at(r.fields[j]-inputs).rule.roles.size();
                require(s.key[j]<nr);
                s.key[j]=Id(nr-1-s.key[j]);
            }
        }
        std::sort(r.spell.begin(),r.spell.end(),
                  [](const Spelling& a,const Spelling& b){return a.key<b.key;});
        r.witness();
    }
}
void serve(Mode mode,unsigned seed) {
    Model model(mode);
    Stats s;
    bool frozen=false;
    for(;;) {
        auto in=line();
        std::string cmd;
        require(bool(in>>cmd));
        if(cmd=="X") { finish(in); return; }
        if(cmd=="M") {
            finish(in);
            rusage usage{};
            require(!getrusage(RUSAGE_SELF,&usage));
            std::cout<<usage.ru_maxrss<<std::endl;
        } else if(cmd=="T") {
            finish(in); require(!frozen && model.nodes.size()<7);
            unsigned a=0,b=0;
            auto d=batch(model,a);
            Training fit(model,a,seed+unsigned(model.nodes.size())*97,s);
            // The discovery batch starts at the common unseen-action prior.
            const auto initial=model.predict(Memory{},a);
            require(initial.depth==0 && initial.q==uniform());
            fit.discover(std::move(d),answers());
            auto v=batch(model,b);
            require(a==b);
            fit.commit(v);
            fit.publish(v,answers());
        } else if(cmd=="P") {
            frozen=true;
            unsigned cut;
            require(bool(in>>cut) && cut<=3 && (!cut || mode==Mode::Full));
            Input input(in);
            auto state=model.observe(input.cue,cut);
            state.advance(input.gap,mode==Mode::Expire);
            auto result=model.predict(state,address(in));
            std::cout<<result.depth<<' '<<result.path<<' '<<result.sources<<' '<<result.walked;
            for(auto p:result.q) std::cout<<' '<<p;
            std::cout<<std::endl;
        } else if(cmd=="R") {
            finish(in);
            frozen=true;
            renameRoles(model);
            std::cout<<"RENAMED"<<std::endl;
        } else if(cmd=="S") {
            finish(in);
            std::cout<<"STATS "<<model.bytes()<<' '<<s.tried<<' '<<s.shortlisted<<' '
                     <<s.walks<<' '<<s.promoted<<' '<<s.merges<<' '<<model.nodes.size();
            // Definition edges only. No occurrence IDs, learned counts or payloads.
            size_t index=0;
            for(auto& n:model.nodes) {
                unsigned parents=0,raw=0;
                for(auto j:n.rule.fields) {
                    if(j<inputs) raw|=1u<<j;
                    else parents|=1u<<(j-inputs);
                }
                std::cout<<' '<<parents<<' '<<raw<<' '<<n.rule.roles.size()<<' '<<n.rule.walked
                         <<' '<<s.added.at(index++)<<' '<<(n.rule.contrast!=unknown);
            }
            std::cout<<std::endl;
        } else require(false);
    }
}
}
int main(int argc,char** argv) {
    try {
        require(argc==3);
        const std::map<std::string,Mode> modes{
            {"full",Mode::Full},{"flat",Mode::Flat},{"one",Mode::One},
            {"unmerged",Mode::Unmerged},{"broken",Mode::Broken},{"expire",Mode::Expire},
            {"direct",Mode::Direct},{"shuffled",Mode::Shuffled},{"no_text",Mode::NoText},
            {"no_image",Mode::NoImage},{"no_sound",Mode::NoSound}};
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::cout.exceptions(std::ios::badbit|std::ios::failbit);
        serve(modes.at(argv[1]),unsigned(std::stoul(argv[2])));
        return 0;
    } catch(const std::exception&) {
        std::cerr<<"learner protocol or invariant failure\n"; return 1;
    }
}
