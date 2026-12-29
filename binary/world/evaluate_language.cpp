// Frozen, independent QA queries. Optional demonstrations are visible to
// the retrieval baseline only. All scores are integer counts.
#include "world.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Tokens=std::vector<std::string>;
Tokens tokens(const std::string& text) {
    Tokens out;
    bool start=true;
    for(unsigned char c:text) {
        if(!std::isalnum(c)) { start=true; continue; }
        if(start) out.emplace_back();
        out.back()+=char(std::tolower(c));
        start=false;
    }
    return out;
}
std::string clean(std::string s) {
    for(char& c:s) if(c=='\t' || c=='\r' || c=='\n') c=' ';
    return s;
}
struct Row {
    std::string id,evidence,question,answer;
};
template<class F> void readRows(const char* path,F use) {
    std::ifstream in(path);
    if(!in) throw std::runtime_error(std::string("cannot open ")+path);
    std::string line;
    size_t n=0;
    while(std::getline(in,line)) {
        ++n;
        if(!line.empty() && line.back()=='\r') line.pop_back();
        auto a=line.find('\t'), b=line.find('\t',a+1), c=line.find('\t',b+1);
        if(a==line.npos || b==line.npos || c==line.npos || line.find('\t',c+1)!=line.npos ||
           !a || b==a+1 || c==b+1 || c+1==line.size() || line.size()>UINT32_MAX)
            throw std::runtime_error(std::string(path)+":"+std::to_string(n)+" expected four TSV fields");
        use(Row{line.substr(0,a),line.substr(a+1,b-a-1),line.substr(b+1,c-b-1),line.substr(c+1)});
    }
    if(!in.eof() || in.bad() || !n) throw std::runtime_error(std::string("invalid or empty file ")+path);
}

struct Bags {
    Tokens both,query;
    explicit Bags(const Row& row):both(tokens(row.evidence+" "+row.question)),query(tokens(row.question)) {
        std::sort(both.begin(),both.end());
        std::sort(query.begin(),query.end());
    }
};
struct Demo { Bags bags; std::string answer; };
struct Ratio {
    uint64_t num=0,den=1;
    bool operator<(Ratio b) const { return num*b.den<b.num*den; }
};
Ratio jaccard(const Tokens& a,const Tokens& b) {
    size_t i=0,j=0,common=0;
    while(i<a.size() && j<b.size()) {
        if(a[i]<b[j]) ++i;
        else if(b[j]<a[i]) ++j;
        else { ++i; ++j; ++common; }
    }
    uint64_t total=uint64_t(a.size())+b.size()-common;
    return {common,total?total:1};
}
// Multiset Jaccard. Break ties by question similarity, then first demo.
const std::string& nearest(const std::vector<Demo>& train,const Bags& test) {
    const Demo* best=&train.front();
    Ratio top;
    for(const auto& d:train) {
        auto r=jaccard(test.both,d.bags.both);
        if(r<top) continue;
        if(top<r || jaccard(test.query,best->bags.query)<jaccard(test.query,d.bags.query)) {
            best=&d;
            top=r;
        }
    }
    return best->answer;
}

struct Score {
    uint64_t total=0,exact=0,verbatim=0,unknown=0,trueAbstain=0,falseAbstain=0;
    bool add(const std::string& expected,const std::string& answer) {
        const auto gold=tokens(expected), pred=tokens(answer);
        const bool missing=gold==Tokens{"unknown"}, abstain=pred==Tokens{"unknown"};
        ++total;
        exact+=gold==pred;
        verbatim+=expected==answer;
        unknown+=missing;
        trueAbstain+=missing && abstain;
        falseAbstain+=!missing && abstain;
        return gold==pred;
    }
    void report(const char* method) const {
        std::cout<<"method="<<method<<" total="<<total<<" exact="<<exact<<" verbatim="<<verbatim
                 <<" answerable="<<total-unknown<<" answerable_correct="<<exact-trueAbstain
                 <<" unknown="<<unknown<<" true_abstentions="<<trueAbstain
                 <<" false_abstentions="<<falseAbstain<<" missed_unknown="<<unknown-trueAbstain<<'\n';
    }
};
} // namespace

int main(int argc,char** argv) try {
    if(argc!=3 && argc!=4) throw std::invalid_argument("usage: evaluate_language MODEL TEST.tsv [TRAIN.tsv]");
    const auto m=world::Model::open(argv[1]);
    std::vector<Demo> train;
    if(argc==4) readRows(argv[3],[&](const Row& r){ train.push_back({Bags(r),r.answer}); });
    Score model,retrieval;
    std::cout<<"id\texpected\tpredicted\tcorrect\tproof\tscore";
    if(!train.empty()) std::cout<<"\tnearest\tnearest_correct";
    std::cout<<'\n';
    readRows(argv[2],[&](const Row& r){
        const auto result=m.ask(r.evidence,r.question);
        std::cout<<clean(r.id)<<'\t'<<clean(r.answer)<<'\t'<<clean(result.answer)<<'\t'
                 <<model.add(r.answer,result.answer)<<'\t'<<clean(result.proof)<<'\t'<<+result.score;
        if(!train.empty()) {
            const Bags test(r);
            const auto& copy=nearest(train,test);
            std::cout<<'\t'<<clean(copy)<<'\t'<<retrieval.add(r.answer,copy);
        }
        std::cout<<'\n';
    });
    model.report("model");
    if(!train.empty()) retrieval.report("nearest");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
