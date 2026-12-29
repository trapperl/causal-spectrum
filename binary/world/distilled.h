#pragma once
#include "language.h"
#include "partition.h"
#include <fstream>
#include <unordered_map>

namespace world {
// The student sees the spelling and positions, any frozen teacher codes,
// and the demonstrations. No list of English words, relations or POS tags.
class Distilled {
    friend struct EvidenceTrace;
    using S=std::string;
    using Bits=std::array<uint64_t,4>;
    using X=Partition::X;
    using Y=Partition::Y;
    using Row=std::vector<std::pair<uint8_t,uint32_t>>;
    struct Entry {
        uint32_t n=0,role=0,mass=0;
        uint8_t rank=0;
        bool known=false;
        Bits code{};
    };
    struct Token {
        S word;
        unsigned begin,end,sentence;
        uint8_t shape,stop;
        const Entry* e=nullptr;
        unsigned rank() const {return e?e->rank:0;}
        unsigned freq() const {return e?e->n:0;}
    };
    using Tokens=std::vector<Token>;
    static constexpr unsigned common=63, columns=2*(common+1), gateWidth=16;
    std::map<S,Entry> vocab;
    std::vector<Row> roles;
    std::array<uint32_t,columns> degree{};
    Partition tags,gate;
    uint32_t accepted=0,miss=0,negative=0,coded=0,calibration=0;
    static bool punct(uint8_t b) {
        return (b>=33 && b<=47)||(b>=58 && b<=64)||(b>=91 && b<=96)||(b>=123 && b<=126);
    }
    static S fold(S s) {
        for(auto& c:s) if(c>='A' && c<='Z') c+=32;
        return s;
    }
    static uint32_t hash(const S& s) {
        uint32_t h=2166136261u;
        for(uint8_t b:s) h=(h^b)*16777619u;
        return h;
    }
    static unsigned lg(unsigned n) { return n?32-__builtin_clz(n):0; }
    static uint8_t cap(unsigned n) {return uint8_t(std::min(n,255u));}
    Tokens parse(const S& s) const {
        if(s.size()>65536) throw std::length_error("oversized distillation text");
        Tokens result;
        unsigned sentence=0;
        for(unsigned i=0;i<s.size();) {
            if(uint8_t(s[i])<=32) {++i;continue;}
            unsigned a=i;
            while(i<s.size() && uint8_t(s[i])>32) ++i;
            unsigned b=i;
            while(a<b && punct(s[a])) ++a;
            while(a<b && punct(s[b-1])) --b;
            uint8_t stop=0;
            for(unsigned z=b;z<i;++z) {
                if(s[z]=='.'||s[z]=='!'||s[z]=='?') stop=2;
                else if(stop==0) stop=1;
            }
            if(a<b) {
                auto w=fold(s.substr(a,b-a));
                uint8_t shape=(s[a]>='A' && s[a]<='Z')?2:1;
                if(w.find_first_of("0123456789")!=S::npos) shape=3;
                auto p=vocab.find(w);
                result.push_back({w,a,b,sentence,shape,stop,p==vocab.end()?nullptr:&p->second});
            }
            if(stop==2) ++sentence;
        }
        return result;
    }
    // Each occurrence contributes an independent left and right column.
    // Group proportional empirical rows, preserving every spelling's mass.
    void build(const std::vector<std::array<S,4>>& rows) {
        uint64_t total=0;
        for(auto& r:rows) for(int j:{1,2}) for(auto& t:parse(r[j])) {
            if(++total>16000000) throw std::length_error("training token limit");
            if(t.word.size()<=96) ++vocab[t.word].n;
        }
        if(vocab.size()>500000) throw std::length_error("vocabulary limit");
        std::vector<Entry*> order;
        for(auto& p:vocab) order.push_back(&p.second);
        std::stable_sort(order.begin(),order.end(),[](auto a,auto b){return a->n>b->n;});
        for(unsigned i=0;i<common && i<order.size();++i) order[i]->rank=i+1;
        std::unordered_map<const Entry*,std::map<uint8_t,uint32_t>> matrix;
        for(auto& r:rows) for(int j:{1,2}) {
            auto tokens=parse(r[j]);
            for(unsigned i=0;i<tokens.size();++i) if(auto e=tokens[i].e) {
                auto& row=matrix[e];
                ++row[i?tokens[i-1].rank():0];
                ++row[common+1+(i+1<tokens.size()?tokens[i+1].rank():0)];
            }
        }
        std::map<Row,unsigned> index;
        for(auto& p:vocab) {
            auto& e=p.second;
            auto& row=matrix.at(&e);
            for(auto [k,v]:row) {
                degree[k]+=v;
                e.mass=std::gcd(e.mass,v);
            }
            Row key;
            for(auto [k,v]:row) key.emplace_back(k,v/e.mass);
            auto r=index.emplace(key,roles.size());
            if(r.second) roles.push_back(key);
            e.role=r.first->second;
        }
    }
    void codes(std::istream& src) {
        S line;
        std::set<S> seen;
        while(std::getline(src,line)) {
            size_t k=line.find('\t');
            auto w=line.substr(0,k);
            if(!k || k>96 || line.size()!=k+65 || !seen.insert(w).second ||
               seen.size()>100000) throw std::invalid_argument("bad teacher vocabulary");
            Bits b{};
            for(unsigned i=0;i<64;++i) {
                auto c=line[i+k+1];
                if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))
                    throw std::invalid_argument("bad teacher code");
                b[i/16]=b[i/16]*16+(c<='9'?c-'0':c-'a'+10);
            }
            auto it=vocab.find(w);
            if(it!=vocab.end()) {
                it->second.known=true; it->second.code=b; ++coded;
            }
        }
        if(!src.eof() || src.bad() || !coded) throw std::invalid_argument("no usable codes");
    }
    // W 1_Q with W = D_r^-1 M D_c^-1 M^T. Retaining the two passes
    // makes this linear in the active rows, without a word-by-word matrix.
    using Probe=std::array<uint32_t,columns>;
    Probe probe(const Tokens& q) const {
        Probe a{};
        std::set<const Entry*> seen;
        for(auto& t:q) if(t.e && seen.insert(t.e).second)
            for(auto [k,n]:roles[t.e->role]) a[k]+=t.e->mass*n;
        for(unsigned k=0;k<columns;++k)
            if(degree[k]) a[k]=uint64_t(a[k])*UNIT/degree[k];
        return a;
    }
    unsigned readout(const Token& t,const Probe& a) const {
        if(!t.e) return 0;
        uint64_t z=0;
        for(auto [k,n]:roles[t.e->role]) z+=uint64_t(n)*a[k];
        return z*t.e->mass/(2*t.e->n);
    }
    static unsigned affinity(const Token& a,const Token& b) {
        if(!a.e || !b.e || !a.e->known || !b.e->known) return 0;
        unsigned diff=0;
        for(unsigned j=0;j<4;++j) diff+=__builtin_popcountll(a.e->code[j]^b.e->code[j]);
        return 256-diff;
    }
    struct View {
        Tokens v;
        std::vector<X> x;
        X info{};
        unsigned nearest=0;
    };
    View features(const S& passage,const S& question) const {
        View d;
        d.v=parse(passage);
        auto& v=d.v;
        auto q=parse(question);
        if(v.empty() || q.empty()) {d.v.clear();return d;}
        if(v.size()>4096 || q.size()>256) throw std::length_error("oversized question or passage");
        auto probeQ=probe(q);
        unsigned n=v.size(),m=q.size(),lines=v.back().sentence+1;
        std::vector<unsigned> match(n),amount(n),semantic(n),shared(n),local(n),line(lines),freq(n);
        std::vector<unsigned> found(m),closest(m),bestAlt(m);
        std::map<S,unsigned> times;
        for(auto& t:v) ++times[t.word];
        unsigned total=0;
        for(unsigned j=0;j<m;++j) total+=1+16-std::min(16u,lg(q[j].freq()));
        for(unsigned i=0;i<n;++i) {
            auto& t=v[i];
            freq[i]=lg(t.freq());
            shared[i]=lg(readout(t,probeQ));
            for(unsigned j=0;j<m;++j) {
                unsigned sim=affinity(t,q[j]);
                if(t.word==q[j].word) {
                    found[j]=1;
                    match[i]=j+1;
                    amount[i]=1+16-std::min(16u,freq[i]);
                } else {
                    semantic[i]=std::max(semantic[i],sim);
                    bestAlt[j]=std::max(bestAlt[j],sim);
                }
                auto len=std::min(t.word.size(),q[j].word.size());
                unsigned k=0;
                while(k<len && t.word[k]==q[j].word[k]) ++k;
                closest[j]=std::max(closest[j],unsigned(100*k/std::max(t.word.size(),q[j].word.size())));
            }
            line[t.sentence]+=amount[i];
        }
        unsigned peak=*std::max_element(line.begin(),line.end()),covered=0,approx=0,sem=0,hits=0;
        for(unsigned j=0;j<m;++j) {
            unsigned w=1+16-std::min(16u,lg(q[j].freq()));
            covered+=found[j]*w; hits+=found[j];
            approx+=w*closest[j]; sem+=w*(found[j]?256:bestAlt[j]);
        }
        std::vector<unsigned> left(n),right(n);
        for(unsigned i=0;i<n;++i) {
            left[i]=!i?255:amount[i-1]?1:std::min(255u,1+left[i-1]);
            unsigned j=n-1-i;
            right[j]=!i?255:amount[j+1]?1:std::min(255u,1+right[j+1]);
            for(unsigned k=i>8?i-8:0;k<n && k<=i+8;++k)
                if(v[i].sentence==v[k].sentence && i!=k)
                    local[i]+=(9-(i>k?i-k:k-i))*amount[k];
        }
        unsigned near=0,top=*std::max_element(local.begin(),local.end());
        d.x.resize(n);
        for(unsigned i=0;i<n;++i) {
            auto& t=v[i];
            unsigned z=t.sentence;
            unsigned score=match[i]?0:local[i]+line[z]*2;
            if(score>near) {near=score;d.nearest=i;}
            X& x=d.x[i];
            x[0]=q[0].rank(); x[1]=m>1?q[1].rank():0;
            x[2]=cap(m); x[3]=cap(t.word.size()); x[4]=t.shape; x[5]=t.stop;
            x[6]=t.rank(); x[7]=freq[i]; x[8]=cap(times.at(t.word));
            x[9]=cap(match[i]); x[10]=amount[i]; x[11]=cap(local[i]/2);
            x[12]=cap(line[z]); x[13]=line[z]==peak;
            x[14]=cap(255*line[z]/std::max(1u,peak)); x[15]=cap(255*local[i]/std::max(1u,top));
            x[16]=cap(left[i]); x[17]=cap(right[i]);
            x[18]=!i || v[i-1].sentence!=z; x[19]=i+1==n || v[i+1].sentence!=z;
            x[20]=cap(255*i/n); x[21]=cap(255*covered/total);
            x[22]=cap(shared[i]); x[23]=cap(semantic[i]); x[24]=cap(affinity(t,q[0]));
            x[25]=m>1?cap(affinity(t,q[1])):0;
            unsigned k=26;
            for(int offset:{-1,1,-2,2}) {
                int ix=int(i)+offset;
                if(ix>=0 && ix<int(n)) {
                    x[k]=v[ix].rank(); x[k+1]=v[ix].shape; x[k+2]=cap(match[ix]);
                    x[k+3]=freq[ix]; x[k+4]=cap(semantic[ix]); x[k+5]=v[ix].stop;
                }
                k+=6;
            }
            x[50]=i?shared[i-1]:0;
            x[51]=i+1<n?shared[i+1]:0;
        }
        auto& a=d.info;
        a[0]=cap(m); a[1]=cap(hits); a[2]=cap(m-hits); a[3]=cap(255*covered/total);
        a[4]=cap(approx/total); a[5]=cap(sem/total); a[6]=cap(peak);
        a[7]=cap(top/2); a[8]=cap(100*peak/total); a[9]=cap(lines);
        a[10]=q[0].rank(); a[11]=m>1?q[1].rank():0;
        return d;
    }
    struct Guess {
        S span="-",nearest="-";
        X info{};
        unsigned begin=0,end=0;
        int score=0;
    };
    // A transient observation for 166, never part of a checkpoint.
    struct SpanScore { unsigned first,last; int score; };
    // Labels 0..4 denote outside, single, begin, interior, end.
    // Compare whole spans. Interior support is averaged so that extending
    // a weak span cannot buy an arbitrary score through length alone.
    Guess rank(const View& d,const S& s,std::vector<SpanScore>* spans=nullptr) const {
        Guess b;
        auto& v=d.v;
        if(v.empty()) return b;
        b.info=d.info;
        b.nearest=s.substr(v[d.nearest].begin,v[d.nearest].end-v[d.nearest].begin);
        std::vector<Y> laws;
        for(auto& x:d.x) laws.push_back(tags.predict(x));
        int next=0;
        for(unsigned i=0;i<v.size();++i) {
            unsigned inside=0;
            for(unsigned j=i;j<v.size() && j<i+32;++j) {
                int score;
                if(j==i) score=2*laws[i][1]+laws[i][2]+laws[i][4];
                else {
                    auto l=laws[i][2]+laws[i][1]/2;
                    auto r=laws[j][4]+laws[j][1]/2;
                    auto strength=j==i+1?(l+r)/2:inside/(j-i-1);
                    score=(3*(l+r)+2*strength)/4;
                    inside+=laws[j][3];
                }
                if(spans) spans->push_back({i,j,score});
                if(score>b.score) {
                    next=b.score; b.score=score;
                    b.begin=v[i].begin; b.end=v[j].end;
                } else next=std::max(next,score);
            }
        }
        if(b.score) b.span=s.substr(b.begin,b.end-b.begin);
        b.info[12]=cap(b.score/512);
        b.info[13]=cap((b.score-next)/256);
        b.info[14]=cap(b.end-b.begin);
        b.info[15]=cap(255u*b.begin/std::max<size_t>(1,s.size()));
        return b;
    }
    static std::vector<uint8_t> labels(const S& s,const S& a,const Tokens& v) {
        std::vector<uint8_t> y(v.size());
        if(a=="-") return y;
        // Multiple literal mentions may all support the same answer.
        size_t i=0;
        while((i=s.find(a,i))!=S::npos) {
            unsigned lo=0,hi=v.size();
            while(lo<hi && v[lo].end<=i) ++lo;
            while(hi>lo && v[hi-1].begin>=i+a.size()) --hi;
            if(hi>lo && v[lo].begin>=i && v[hi-1].end<=i+a.size()) {
                for(unsigned j=lo;j<hi;++j) y[j]=3;
                y[lo]=2; y[hi-1]=4;
                if(hi==lo+1) y[lo]=1;
            }
            i+=a.size();
        }
        return y;
    }
    void train(std::istream& file,std::istream* code,bool walk) {
        std::vector<std::array<S,4>> rows;
        std::set<S> ids;
        S line;
        uint64_t bytes=0;
        while(std::getline(file,line)) {
            if(!line.empty() && line.back()=='\r') line.pop_back();
            std::array<S,4> r;
            std::istringstream in(line);
            for(auto& item:r) if(!std::getline(in,item,'\t') || item.empty())
                throw std::invalid_argument("expected id passage question answer");
            bytes+=line.size();
            if(!in.eof() || !ids.insert(r[0]).second || ids.size()>150000 ||
               line.find('\0')!=S::npos || line.size()>65536 || bytes>256000000)
                throw std::invalid_argument("invalid distillation rows");
            if(r[3]=="!") {++miss;continue;}
            if(r[3]!="-" && r[1].find(r[3])==S::npos)
                throw std::invalid_argument("answer is not in the passage");
            negative+=r[3]=="-";
            rows.push_back(std::move(r));
        }
        if(!file.eof() || file.bad() || negative==rows.size())
            throw std::invalid_argument("need positive distillation rows");
        accepted=rows.size();
        build(rows);
        if(code) codes(*code);
        // Hold out whole passages for the optional abstention learner.
        // Only unlabelled spelling/context statistics use the full input.
        bool split=accepted>=256 && negative>=12;
        std::vector<Partition::Example> data;
        std::mt19937 rng(151);
        unsigned positive=0;
        for(auto& r:rows) if(!split || hash(r[1])%5!=0) {
            auto d=features(r[1],r[2]);
            auto y=labels(r[1],r[3],d.v);
            if(r[3]!="-" && std::none_of(y.begin(),y.end(),[](uint8_t z){return z>0;})) {
                ++unaligned; continue;
            }
            for(unsigned i=0;i<d.v.size();++i) {
                if(!y[i] && rng()%8!=0) continue;
                // With these fields constant the tree cannot ask about
                // them. This also removes the walk at inference.
                if(!walk) d.x[i][22]=d.x[i][50]=d.x[i][51]=0;
                data.push_back({d.x[i],y[i]});
                positive+=y[i]!=0;
            }
        }
        if(!positive) throw std::invalid_argument("no aligned training spans");
        tags.fit(data);
        data.clear();
        if(split) {
            unsigned abstain=0;
            for(auto& r:rows) if(hash(r[1])%5==0) {
                auto b=rank(features(r[1],r[2]),r[1]);
                data.push_back({b.info,uint8_t(r[3]!="-")});
                abstain+=r[3]=="-";
            }
            calibration=data.size();
            if(abstain && abstain<calibration) gate.fit(data,gateWidth);
        }
    }
    uint32_t unaligned=0;
public:
    static Distilled fit(std::istream& file,std::istream* code=nullptr,bool walk=true) {
        Distilled d; d.train(file,code,walk); return d;
    }
    bool ready() const {return !tags.empty();}
    unsigned examples() const {return accepted;}
    S stats() const {
        std::ostringstream s;
        s<<"distilled="<<accepted<<" rejected="<<miss<<" null="<<negative
         <<" unaligned="<<unaligned<<" codes="<<coded<<" words="<<vocab.size()
         <<" shared_rows="<<roles.size()<<" nodes="<<tags.size()
         <<" calibration="<<calibration<<" gate_nodes="<<gate.size();
        return s.str();
    }
    Language::Answer ask(const S& s,const S& q,S* nearest=nullptr) const {
        if(!ready()) throw std::logic_error("no distilled reader");
        auto b=rank(features(s,q),s);
        if(nearest) *nearest=b.nearest;
        auto pass=gate.empty()?Partition::scale:gate.predict(b.info)[1];
        if(b.score==0 || pass<Partition::scale/2)
            return {"UNKNOWN","distilled_abstain="+std::to_string(pass),b.score};
        return {b.span,"distilled_bytes="+std::to_string(b.begin)+".."+std::to_string(b.end)+
            " support="+std::to_string(pass),b.score};
    }
    void save(std::ostream& out) const {
        for(auto v:{accepted,miss,negative,coded,calibration,unaligned}) write(out,v);
        count(out,roles.size());
        for(auto& r:roles) {
            count(out,r.size());
            for(auto [k,n]:r) {write(out,k);write(out,n);}
        }
        count(out,vocab.size());
        for(auto& [w,e]:vocab) {
            count(out,w.size()); out.write(w.data(),w.size());
            write(out,e.n); write(out,e.role); write(out,e.mass);
            write(out,e.rank); write(out,uint8_t(e.known));
            if(e.known) for(auto v:e.code) write(out,v);
        }
        tags.save(out); gate.save(out);
    }
    static Distilled load(std::istream& in) {
        Distilled d;
        auto u=[&](){return read<uint32_t>(in);};
        auto bad=[](){throw std::runtime_error("invalid distillation state");};
        d.accepted=u();d.miss=u();d.negative=u();d.coded=u();d.calibration=u();d.unaligned=u();
        if(uint64_t(d.accepted)+d.miss>150000 || d.negative>=d.accepted ||
           d.calibration>=d.accepted || d.unaligned>d.accepted) bad();
        size_t r=sizeOf(in,500000);
        std::vector<uint64_t> sums(r);
        for(unsigned i=0;i<r;++i) {
            Row row;
            size_t n=sizeOf(in,columns);
            if(!n) bad();
            while(n--) {
                auto k=read<uint8_t>(in);auto a=u();
                if(!a || k>=columns || (!row.empty() && row.back().first>=k)) bad();
                sums[i]+=a;
                if(sums[i]>32000000) bad();
                row.emplace_back(k,a);
            }
            d.roles.push_back(std::move(row));
        }
        size_t words=sizeOf(in,500000);
        uint32_t known=0;
        uint64_t total=0;
        while(words--) {
            S key(sizeOf(in,96),0);
            if(key.empty() || !in.read(key.data(),key.size())) bad();
            Entry e;
            e.n=u(); e.role=u(); e.mass=u(); e.rank=read<uint8_t>(in);
            auto flag=read<uint8_t>(in);
            total+=e.n;
            if(flag>1 || !e.n || total>16000000 || e.rank>common || e.role>=r ||
               sums[e.role]*e.mass!=2*e.n) bad();
            if(flag) {e.known=true;++known;for(auto& b:e.code) b=read<uint64_t>(in);}
            if(!d.vocab.emplace(key,e).second) bad();
            for(auto [k,n]:d.roles[e.role]) d.degree[k]+=n*e.mass;
        }
        if(known!=d.coded || !total) bad();
        d.tags=Partition::load(in);
        d.gate=Partition::load(in,gateWidth);
        if(!d.ready() || (!d.gate.empty() && !d.calibration)) bad();
        return d;
    }
};
} // namespace world
