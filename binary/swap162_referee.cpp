// Separate executable. Regenerate the private world, check the delivered
// recording byte for byte, then score the sealed replies without feedback.
#include "swap162_io.h"
#include <algorithm>

namespace s162 {
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
void merge(Metrics& dst,const Metrics& src) {
    for (auto& e : src) require(dst.insert(e).second,"metric collision");
}
void emit(const Metrics& m) {
    std::cout << '{';
    bool comma=false;
    for (auto& [key,value] : m) {
        if (comma) std::cout << ',';
        std::cout << '"' << key << "\":" << value;
        comma=true;
    }
    std::cout << '}';
}
int cell(const Mask& pins,const Record& row,int k) {
    int x=row.mode;
    for (auto it=pins.rbegin();it!=pins.rend();++it)
        x=x*2+((row.pins[k][*it/64]>>(*it%64))&1);
    return x;
}

Metrics frequency_and_raw(const Tape& t,const Truth& g,const Result& certified,
                          const Result& f) {
    require(f.n==certified.n && int(f.scopes.size())==t.m,"frequency dimensions");
    Metrics m;
    bool conflict=false;
    int correct=0,first2=0;
    for (int j=0;j<t.m;j++) {
        auto& s=f.scopes[j];
        require(s.witnesses.empty() && s.pins.size()==8 &&
                std::is_sorted(s.pins.begin(),s.pins.end()) &&
                s.pins.front()>=0 && s.pins.back()<t.d,"frequency scope");
        correct+=s.pins==g.scopes[j];
        first2+=j<2 && s.pins==g.scopes[j];
        Table guess,oracle;
        guess.fill(255); oracle.fill(255);
        for (int i=0;i<f.n;i++) for (int side=0;side<2;side++) {
            auto& row=t.rows[i];
            int v=row.lamps[side][j];
            auto& z=guess[cell(s.pins,row,side)];
            if (z==255) z=v;
            else if (z!=v) conflict=true;
            oracle[cell(g.scopes[j],row,side)]=v;
        }
        require(guess==s.table,"frequency projection");
        m["frequency_holes"]+=std::count(guess.begin(),guess.end(),255);
        for (int k=0;k<1024;k++) {
            if (oracle[k]==255) ++m["raw_holes"];
            else {
                require(oracle[k]==g.tables[j][k],"raw lookup");
                ++m["raw_correct"];
            }
        }
    }
    m["raw_bytes"]=6+t.m*(16+1024); // d,m,zero dictionaries; sorted 16-bit pins
    m["frequency_scopes"]=correct;
    m["frequency_first2"]=first2;
    m["frequency_all"]=correct==t.m;
    m["frequency_conflict"]=conflict;
    m["frequency_parts"]=f.parts.size();
    m["frequency_masks"]=f.stats.size();
    require(conflict==f.conflict,"frequency conflict");
    if (conflict) require(f.stats.empty() && f.parts.empty(),"frequency contradiction");
    // Compare the *outputs* of the two searches, not just their input scopes.
    bool same=f.parts.size()==certified.parts.size() && f.stats.size()==certified.stats.size();
    for (size_t k=0;same && k<f.parts.size();k++) {
        auto& a=f.parts[k]; auto& b=certified.parts[k];
        same=a.pins==b.pins && a.cls==b.cls && a.relation==b.relation;
    }
    for (size_t k=0;same && k<f.stats.size();k++) {
        auto& a=f.stats[k]; auto& b=certified.stats[k];
        same=a.mask==b.mask && a.same==b.same && a.diff==b.diff && a.unknown==b.unknown;
    }
    bool localized=std::all_of(certified.scopes.begin(),certified.scopes.end(),
                                [](auto& s){return s.pins.size()==8;});
    if (correct==t.m && localized) require(same && !conflict,"frequency replay");
    m["frequency_tie"]=correct==t.m && localized && same && !conflict;
    return m;
}
void score(const Tape& t,const Truth& g,uint64_t shuffle,uint64_t fresh) {
    Pipe<false> input;
    Tape sent{};
    input.tape(sent,24576);
    require(t.d==sent.d && t.m==sent.m,"recording dimensions");
    for (size_t i=0;i<t.rows.size();i++) {
        auto& a=t.rows[i]; auto& b=sent.rows[i];
        require(a.mode==b.mode && a.pins==b.pins && a.lamps==b.lamps,"recording mismatch");
    }
    std::cout << '{';
    for (int n : lengths) {
        Result r{};
        size_t start=input.bytes;
        input.packet(r);
        require(r.n==n,"prefix shape");
        Metrics m=verify(sent,g,r);
        m["proof_bytes"]=input.bytes-start; // complete proof including projected tables
        m["records"]=n;
        m["support_offers"]=0;
        for (int i=0;i<n;i++) for (int j=0;j<t.m;j++)
            m["support_offers"]+=4*(t.rows[i].lamps[0][j]!=t.rows[i].lamps[1][j]);
        m["projected_frames"]=2*n*m.at("scopes");
        Bytes b;
        if (n==24576) input.blob(b);
        Result f{};
        start=input.bytes;
        input.packet(f);
        m["frequency_packet_bytes"]=input.bytes-start;
        merge(m,frequency_and_raw(sent,g,r,f));
        if (n==24576) {
            m["proposals"]=g.proposals;
            merge(m,controls(sent,g,shuffle));
            if (m["complete"]) {
                merge(m,check_decoder(sent,g,r,b,fresh));
                m["decoder_checked"]=1;
            } else m["decoder_checked"]=0;
        }
        if (n!=lengths[0]) std::cout << ',';
        std::cout << '"' << n << "\":";
        emit(m);
    }
    std::cout << "}\n";
    end_input();
}
} // namespace
} // namespace s162

int main(int argc,char** argv) try {
    using namespace s162;
    streams();
    if (argc!=2) return 2;
    std::string action=argv[1];
    int d,view;
    uint64_t shuffle,fresh;
    std::array<uint64_t,5> seeds{};
    std::cin >> d >> view;
    for (auto& s : seeds) std::cin >> s;
    std::cin >> shuffle >> fresh;
    require(std::cin.get()=='\n',"seed header");
    Tape t{}; Truth g{};
    generate(t,g,d,view,seeds);
    if (action=="emit") { end_input(); Pipe<true>().tape(t,24576); }
    else if (action=="score") score(t,g,shuffle,fresh);
    else return 2;
    std::cout.flush();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
