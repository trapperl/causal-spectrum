#pragma once
#include "state.h"
#include <set>

namespace world {
// Contrastive span read. A teacher marks an answer in a passage. Competing
// spans in the same passage provide negative evidence. Each context carries
// both counts. No training-time answer string lookup at inference.
class Reader {
    using S=std::string;
    struct Word { S s; size_t pos,end; unsigned line; char kind; };
    using Words=std::vector<Word>;
    struct Cell { uint64_t yes=0,n=0; };
    Cell total;
    std::map<S,Cell> table;
    static bool inside(char c) {
        return (c>='a' && c<='z') || (c>='A' && c<='Z') ||
            (c>='0' && c<='9') || uint8_t(c)>=128 || c=='-' || c=='\'';
    }
    static char kind(const S& w,char c) {
        static const std::set<S> function={"in","to","at","for","by","of","on","as","it","is",
            "was","are","were","and","or","but","an","a","the","from","near","with","then",
            "does","did","about","as","has","had","have","that","which","who","what","where",
            "when","why","whose","how","do","she","his","he","her","they","this","its","there"};
        if(function.count(w)) return 'f';
        if(w.find_first_of("0123456789")!=S::npos) return 'd';
        if(c>='A' && c<='Z') return 'c';
        return 'w';
    }
    static Words parse(const S& text) {
        Words v;
        unsigned line=0;
        for(size_t i=0;i<text.size();) {
            if(!inside(text[i])) {
                char c=text[i++];
                if(c=='.'||c=='?'||c=='!'||c=='\n'||c==';') ++line;
                continue;
            }
            size_t p=i;
            S w;
            while(i<text.size() && inside(text[i])) {
                auto c=text[i++];
                w+=c>='A' && c<='Z'?char(c+32):c;
            }
            v.push_back({w,p,i,line,kind(w,text[p])});
        }
        return v;
    }
    static S folded(const S& s) {
        auto w=parse(s);
        S x;
        for(auto& t:w) x+=t.s+" ";
        return x;
    }
    static S stem(S w) {
        if(w.size()>3 && w.substr(w.size()-2)=="'s") w.resize(w.size()-2);
        if(w.size()>3 && w.back()=='s') w.pop_back();
        if(w.size()>4 && w.substr(w.size()-2)=="ed") w.resize(w.size()-2);
        return w;
    }
    static S number(unsigned n) {return std::to_string(n);}
    static S small(const S& s) {return s.size()<=26?s:"~";}
    template<class F>
    static void spans(const S& context,const S& question,F use) {
        auto v=parse(context),q=parse(question);
        if(q.empty() || v.empty() || v.size()>1024 || q.size()>96) return;
        S type=small(q.front().s);
        if(type=="how" && q.size()>1) type+=" "+small(q[1].s);
        std::set<S> asked;
        for(auto& word:q) if(word.kind!='f') asked.insert(stem(word.s));
        unsigned n=unsigned(v.size());
        std::vector<unsigned> overlap(n),lineScore(v.back().line+1);
        for(unsigned i=0;i<n;++i) {
            overlap[i]=asked.count(stem(v[i].s))>0;
            lineScore[v[i].line]+=overlap[i];
        }
        auto best=*std::max_element(lineScore.begin(),lineScore.end());
        for(unsigned i=0;i<n;++i) {
            unsigned shared=0;
            S form;
            for(unsigned j=i;j<n && v[j].line==v[i].line && j<i+4;++j) {
                form+=v[j].kind;
                shared+=overlap[j];
                bool start=!i || v[i].line!=v[i-1].line;
                bool end=j+1==n || v[j].line!=v[j+1].line;
                S left=start?"#":small(v[i-1].s),right=end?"#":small(v[j+1].s);
                S sides;
                sides+=start?'#':v[i-1].kind;
                sides+=end?'#':v[j+1].kind;
                S near;
                for(unsigned r=1;r<=5;++r) {
                    near+=(i>=r && v[i-r].line==v[i].line && overlap[i-r])?'L':'_';
                    near+=(j+r<n && v[j+r].line==v[i].line && overlap[j+r])?'R':'_';
                }
                auto cover=lineScore[v[i].line];
                std::vector<S> features={
                    "length "+number(j-i+1),"form "+form,"edge "+sides,
                    "before "+left,"after "+right,"left "+left+" "+form,
                    "right "+right+" "+form,"frame "+sides+form,
                    "start "+S(1,v[i].kind)+(start?"s":"i"),
                    "end "+S(1,v[j].kind)+(end?"e":"i"),
                    "first "+small(v[i].s),"last "+small(v[j].s),
                    "overlap "+number(shared),"shared "+number(unsigned(shared>0)),
                    "near "+near,"distance "+number(unsigned(near.find_first_not_of('_'))/2),
                    "line "+number(std::min(cover,3u))+" "+number(unsigned(cover==best)),
                    "lineOutside "+number(std::min(cover-shared,3u)),
                    "linePos "+number(unsigned(!v[i].line))+" "+number(unsigned(v[i].line==v.back().line))
                };
                use(context.substr(v[i].pos,v[j].end-v[i].pos),type,features,cover,best,unsigned(asked.size()));
            }
        }
    }
    static int logQ(uint64_t a) {
        unsigned d=0;
        while(a>UINT32_MAX) {a>>=1;++d;}
        return int(log2q(uint32_t(a)))+int(d*65536);
    }
    // Relative frequency of answer membership among spans sharing this
    // column, shrunk by one positive and one prevalence-matched pool.
    int lift(const S& key) const {
        auto i=table.find(key);
        if(i==table.end() || !total.yes) return 0;
        const auto& c=i->second;
        auto prior=std::max<uint64_t>(1,total.n/total.yes);
        return std::clamp(logQ(c.yes+1)+logQ(prior)-logQ(c.n+prior),-4*65536,4*65536);
    }
public:
    struct Pick { S phrase; int strength=0,gap=0; };
    void teach(const S& context,const S& question,const S& answer) {
        auto label=folded(answer);
        if(parse(answer).size()>4) return;
        if(label!="unknown " && (" "+folded(context)).find(" "+label)==S::npos) return;
        spans(context,question,[&](const S& p,const S& type,const std::vector<S>& keys,unsigned,unsigned,unsigned) {
            bool hit=label!="unknown " && folded(p)==label;
            auto update=[&](Cell& c){++c.n; c.yes+=hit;};
            update(total);
            for(auto& k:keys) {update(table[k]); update(table[type+"|"+k]);}
        });
    }
    Pick readSpan(const S& context,const S& question) const {
        Pick out;
        if(total.yes<16) return out;
        int second=0;
        spans(context,question,[&](const S& p,const S& type,const std::vector<S>& keys,unsigned cover,unsigned best,unsigned asked) {
            if(!cover || (asked>1 && cover<2)) return;
            int value=0;
            for(auto& k:keys) value+=lift(k)+lift(type+"|"+k);
            if(cover<best) value-=3*65536;
            value/=65536/16;
            if(value>out.strength) {
                if(out.phrase!=p) second=out.strength;
                out.phrase=p; out.strength=value;
            } else if(p!=out.phrase) second=std::max(second,value);
        });
        out.gap=out.strength-second;
        return out;
    }
    void save(std::ostream& out) const {
        write(out,total.n); write(out,total.yes); count(out,table.size());
        for(auto& [k,c]:table) {
            count(out,k.size());
            for(auto ch:k) write(out,uint8_t(ch));
            write(out,c.n); write(out,c.yes);
        }
    }
    static Reader load(std::istream& in,uint64_t examples) {
        Reader r;
        r.total.n=read<uint64_t>(in); r.total.yes=read<uint64_t>(in);
        if(r.total.n>4096*examples || r.total.yes>r.total.n) throw std::runtime_error("invalid span totals");
        auto n=sizeOf(in,38*r.total.n);
        while(n--) {
            S k(sizeOf(in,1024),' ');
            for(auto& ch:k) ch=char(read<uint8_t>(in));
            auto count=read<uint64_t>(in), hits=read<uint64_t>(in);
            if(!count || count>r.total.n || hits>count || hits>r.total.yes ||
               !r.table.emplace(k,Cell{hits,count}).second)
                throw std::runtime_error("invalid span evidence");
        }
        return r;
    }
};
} // namespace world
