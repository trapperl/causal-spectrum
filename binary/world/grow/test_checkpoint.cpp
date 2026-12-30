#include "checkpoint.h"
#include "law.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace fs=std::filesystem;
using world::grow::loadFile;
using world::grow::saveFile;

static void check(bool ok) {
    if(!ok) throw std::logic_error("checkpoint fixture failed");
}
template<class F> static void rejects(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::logic_error("checkpoint accepted invalid input");
}
struct Fixture {
    char name[48]="./.grow-test-checkpoint-XXXXXX";
    Fixture() { check(::mkdtemp(name)!=nullptr); }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(name,ec);
    }
    std::string path(const char* file) const { return std::string(name)+"/"+file; }
};
static void put(const std::string& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(bytes.data(),std::streamsize(bytes.size()));
    out.close();
    check(bool(out));
}
static std::string get(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    check(bool(in));
    return std::string(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());
}
static void roundTrip() {
    Fixture tmp;
    auto path=tmp.path("large");
    std::string bytes(2*65536+7,'\0');
    for(size_t i=0;i<bytes.size();++i) bytes[i]=char(i&255);
    world::grow::Row r;
    for(unsigned b:{255u,3u,255u,127u}) r.add(b);
    saveFile(path,[&](std::ostream& out){
        r.save(out);
        out.write(bytes.data(),std::streamsize(bytes.size()));
    });
    check(get(path).substr(0,12)==std::string("CSWORLD8\x02\x00\x00\x00",12));
    check(fs::file_size(path)==12+2+3*5+bytes.size()+16);
    struct stat s{};
    check(!::stat(path.c_str(),&s) && (s.st_mode&077)==0);
    loadFile(path,[&](std::istream& in){
        check(world::grow::Row::load(in).equivalent(r));
        std::string copy(bytes.size(),'\0');
        in.read(copy.data(),std::streamsize(copy.size()));
        check(copy==bytes && in.peek()==std::char_traits<char>::eof());
    });
    auto empty=tmp.path("empty");
    saveFile(empty,[](std::ostream&){});
    loadFile(empty,[](std::istream&){});
    rejects([&]{loadFile(empty,[](std::istream& in){in.get();});});
    rejects([&]{loadFile(path,[](std::istream& in){in.get();});});
    // A short unread suffix must fail even if all bytes were prefetched.
    saveFile(tmp.path("small"),[](std::ostream& out){out<<"ab";});
    rejects([&]{loadFile(tmp.path("small"),[](std::istream& in){in.get();});});
}
// Build a revision-1 envelope without the new writer. Recompute its checksum
// for malformed headers too, so rejecting those requires a version check.
static std::string envelope(uint32_t rev,const std::string& payload) {
    std::string file="CSWORLD8";
    for(unsigned j=0;j<4;++j) file+=char((rev>>(8*j))&255);
    file+=payload;
    uint64_t digest=14695981039346656037ull;
    for(unsigned char b:file) digest=(digest^b)*1099511628211ull;
    for(uint64_t n:{uint64_t(payload.size()),digest})
        for(unsigned j=0;j<8;++j) file+=char((n>>(8*j))&255);
    return file;
}
static void revisions() {
    Fixture tmp;
    const auto old=tmp.path("old"), fresh=tmp.path("fresh");
    const auto original=envelope(1,"abc");
    put(old,original);
    loadFile(old,[&](std::istream& in,unsigned rev){
        check(rev==1 && in.get()=='a' && in.get()=='b' && in.get()=='c');
    });
    bool called=false;
    rejects([&]{loadFile(old,[&](std::istream&){called=true;});});
    check(!called);
    rejects([&]{saveFile(old,[](std::ostream& out){out<<"replacement";});});
    saveFile(fresh,[](std::ostream& out){out<<"abc";});
    check(get(old)==original && get(fresh)==envelope(2,"abc"));
    loadFile(fresh,[&](std::istream& in,unsigned rev){
        check(rev==2 && in.get()=='a' && in.get()=='b' && in.get()=='c');
    });
    const auto bad=tmp.path("bad");
    auto reject=[&](const std::string& bytes){
        put(bad,bytes);
        rejects([&]{loadFile(bad,[&](std::istream&,unsigned){called=true;});});
        check(!called);
    };
    for(uint32_t v:{0u,3u,0x101u,0x01000002u,0xffffffffu}) reject(envelope(v,"abc"));
    auto changed=original;
    changed[8]=2; // valid revision, stale checksum
    reject(changed);
    changed=original;
    changed[12]^=1;
    reject(changed);
    reject(original.substr(0,original.size()-1));
    reject(original+"!");
}
static void rejectCorruption() {
    Fixture tmp;
    const auto path=tmp.path("records");
    saveFile(path,[](std::ostream& out){out<<"observations";});
    const auto good=get(path);
    auto bad=[&](const std::string& bytes){
        put(path,bytes);
        bool called=false;
        rejects([&]{loadFile(path,[&](std::istream&){called=true;});});
        check(!called);
    };
    for(size_t i=0;i<good.size();++i) {
        auto changed=good;
        changed[i]^=1;
        bad(changed);
        bad(good.substr(0,i));
    }
    bad(good+"!");
    // Check the size guard without creating a multi-gigabyte file.
    namespace cp=world::grow::checkpoint_detail;
    cp::Output limit(-1);
    limit.size=cp::maxBody;
    limit.sputc('a');
    bool capped=false;
    try { limit.pubsync(); } catch(const std::length_error&) { capped=true; }
    check(capped);
}
static void noClobber() {
    Fixture tmp;
    const auto path=tmp.path("new");
    rejects([&]{saveFile(path,[](std::ostream& out){
        out<<"half";
        throw std::runtime_error("interrupted fixture");
    });});
    check(fs::is_empty(tmp.name));
    rejects([&]{saveFile(path,[](std::ostream& out){out.setstate(std::ios::badbit);});});
    check(fs::is_empty(tmp.name));
    // A file arriving between the initial check and publication must win.
    rejects([&]{saveFile(path,[&](std::ostream& out){out<<"later"; put(path,"earlier");});});
    check(get(path)=="earlier");
    bool emitted=false;
    rejects([&]{saveFile(path,[&](std::ostream&){emitted=true;});});
    check(!emitted && get(path)=="earlier");
    fs::remove(path);
    check(fs::is_empty(tmp.name));
    fs::create_symlink("elsewhere",path);
    rejects([&]{saveFile(path,[](std::ostream&){});});
    rejects([&]{loadFile(path,[](std::istream&){});});
    check(fs::is_symlink(path) && !fs::exists(tmp.path("elsewhere")));
    rejects([&]{loadFile(tmp.name,[](std::istream&){});});
}
int main() {
    roundTrip(); revisions(); rejectCorruption(); noClobber();
    std::cout<<"grow checkpoint fixtures passed\n";
}
