#pragma once
#include "state.h"
#include "reader.h"
#include <sstream>
#include <set>
#include <numeric>

namespace world {

// A grounded language read. The English front end proposes directed links.
// Demonstrations choose which link sequences a question asks for and which
// positions can be rebound. The separate span counts keep lexical cues.
class Language {
public:
    struct Answer {
        std::string answer="UNKNOWN", proof="no_supported_path";
        int score=0;
    };
private:
    using Text=std::string;
    using List=std::vector<Text>;
    using Row=std::map<Text,uint64_t>;
    using Table=std::map<Text,Row>;
    struct Entity { Text key,value; };
    struct Edge { Entity x,y; Text rel,quote; unsigned line; };
    struct Route { Text query,path,answer,quote; unsigned time; List bindings; };
    Table counts;
    Reader reader;
    uint64_t examples=0,grounded=0,negative=0;
    static Text lower(Text s) {
        for(auto& c:s) if(c>='A' && c<='Z') c=char(c+32);
        return s;
    }
    static bool in(const Text& x,std::initializer_list<const char*> list) {
        for(auto s:list) if(x==s) return true;
        return false;
    }
    static List split(const Text& s) {
        List v;
        std::istringstream stream(s);
        Text t;
        while(stream>>t) v.push_back(t);
        return v;
    }
    static Text join(const List& v,unsigned a=0,unsigned b=~0u) {
        Text s;
        for(unsigned j=a;j<std::min<unsigned>(b,unsigned(v.size()));++j) {
            if(!s.empty()) s+=' ';
            s+=v[j];
        }
        return s;
    }
    static bool article(const Text& w) { return in(w,{"a","an","the"}); }
    static bool prep(const Text& w) {
        return in(w,{"at","to","in","on","from","by","under","over","into","with",
                     "near","of","behind","beside","through","inside","outside","after","for"});
    }
    static List tokens(const Text& s,bool stops=false) {
        List words;
        Text t;
        auto flush=[&]() {
            if(t.empty()) return;
            if(t.size()>2 && t.compare(t.size()-2,2,"'s")==0) t.resize(t.size()-2);
            words.push_back(t); t.clear();
        };
        for(unsigned char c:s) {
            if((c>='0' && c<='9') || (c>='a' && c<='z') ||
               (c>='A' && c<='Z') || c>=128 || c=='-' || c=='\'') t+=char(c);
            else {
                flush();
                if(stops && (c=='.'||c==';'||c=='!'||c=='?'||c==','||c=='\n')) words.push_back(".");
            }
        }
        flush();
        return words;
    }
    static Text key(const Text& s) {
        List v;
        for(auto& w:tokens(lower(s))) if(!article(w)) v.push_back(w);
        return join(v);
    }
    static bool ends(const Text& w,const Text& tail) {
        return w.size()>tail.size()+1 && w.compare(w.size()-tail.size(),tail.size(),tail)==0;
    }
    static Text stem(Text w) {
        if(in(w,{"is","are","was","were","be","been"})) return "be";
        if(in(w,{"has","had"})) return "have";
        if(ends(w,"ies")) return w.substr(0,w.size()-3)+"y";
        if(ends(w,"ches")||ends(w,"shes")||ends(w,"xes")) return w.substr(0,w.size()-2);
        if(ends(w,"ing")) return w.substr(0,w.size()-3);
        if(ends(w,"ed")) {
            if(ends(w,"ved")||ends(w,"red")||ends(w,"ced")||ends(w,"sed"))
                return w.substr(0,w.size()-1);
            return w.substr(0,w.size()-2);
        }
        if(ends(w,"s") && !ends(w,"ss") && !ends(w,"us")) w.pop_back();
        return w;
    }
    static bool predicate(const Text& s) {
        auto w=lower(s);
        return !prep(w) && !article(w) && (stem(w)=="be" || stem(w)=="have" ||
               ends(w,"s") || ends(w,"ed") || in(w,{"took","gave","sold","went","left","brought","found","kept"}));
    }
    // Only local syntactic biases. No list of objects, locations, chess
    // pieces or mappings from question words to answer relations.
    static std::vector<Edge> graph(const Text& passage) {
        auto text=tokens(passage,true);
        if(text.size()>1024) throw std::length_error("passage exceeds 1024 tokens");
        std::vector<Edge> edges;
        List v;
        Entity prev;
        unsigned index=0;
        auto emit=[&]() {
            ++index;
            if(v.size()<3) return;
            unsigned n=unsigned(v.size()),first=0;
            while(first<n && (article(lower(v[first])) ||
                in(lower(v[first]),{"then","now","first","next","later","but","while","although","after"}))) ++first;
            if(first+2>=n) return;
            if(prep(lower(v[first]))) {
                for(unsigned j=first+1;j+3<n;++j) if(article(lower(v[j]))) {first=j+1;break;}
            }
            unsigned verb=first+1;
            while(verb+1<n && !predicate(v[verb])) ++verb;
            if(verb+1==n) verb=first+1;
            unsigned a=first;
            if(verb>first+2 && lower(v[first+1])=="on") a=first+2;
            unsigned z=verb;
            for(unsigned j=a+1;j<z;++j) if(prep(lower(v[j]))) {z=j;break;}
            while(z>a && in(lower(v[z-1]),{"now","then","also","still","later"})) --z;
            if(a>=z) return;
            auto noun=[&](unsigned i,unsigned j)->Entity {
                while(i<j && article(lower(v[i]))) ++i;
                auto val=join(v,i,j);
                return {key(val),val};
            };
            Entity x=noun(a,z);
            if(in(x.key,{"it","he","she","they"})) x=prev;
            if(x.key.empty()) return;
            prev=x;
            Text base=stem(lower(v[verb]));
            unsigned p=verb+1;
            while(p<n && in(lower(v[p]),{"now","still","also","then","back"})) ++p;
            while(p<n) {
                Text rel=base;
                if(prep(lower(v[p]))) rel+=":"+lower(v[p++]);
                unsigned end=p;
                while(end<n && !prep(lower(v[end]))) ++end;
                Entity y=noun(p,end);
                if(!y.key.empty() && x.key!=y.key) {
                    edges.push_back({x,y,rel,join(v)+".",index});
                    edges.push_back({y,x,"-"+rel,join(v)+".",index});
                }
                p=end;
            }
        };
        text.push_back(".");
        for(auto& w:text) {
            if(in(lower(w),{".","and","but","while","although","before"})) {
                emit(); v.clear();
            } else v.push_back(w);
        }
        return edges;
    }
    static Text shape(const List& q,const Text& anchor) {
        List v,x=split(anchor);
        bool bound=false;
        for(unsigned i=0;i<q.size();) {
            if(!bound && i+x.size()<=q.size() && std::equal(x.begin(),x.end(),q.begin()+i)) {
                v.push_back("@"); bound=true; i+=unsigned(x.size());
            } else {
                auto w=q[i++];
                if(!article(w) && !in(w,{"do","does","did","please"})) v.push_back(stem(w));
            }
        }
        return bound?join(v):"";
    }
    static std::vector<Route> candidates(const Text& passage,const Text& question) {
        auto q=tokens(lower(question));
        if(q.empty() || q.size()>96) throw std::length_error("expected question of 1 to 96 tokens");
        auto edges=graph(passage);
        std::vector<Route> out;
        std::map<Text,std::vector<const Edge*>> forward;
        for(auto& e:edges) forward[e.x.key].push_back(&e);
        for(auto& [source,neighbors]:forward) {
            auto query=shape(q,source);
            if(query.empty()) continue;
            std::set<Text> visited{source};
            List slots{neighbors.front()->x.value};
            auto walk=[&](auto&& self,const Text& node,const Text& path,unsigned depth)->void {
                auto it=forward.find(node);
                if(it==forward.end()) return;
                for(auto p:it->second) {
                    auto& e=*p;
                    if(visited.count(e.y.key)) continue;
                    if(out.size()>=4096) throw std::length_error("too many candidate paths");
                    auto code=path.empty()?e.rel:path+" "+e.rel;
                    slots.push_back(e.y.value);
                    out.push_back({query,code,e.y.value,e.quote,e.line,slots});
                    if(depth<3) {
                        visited.insert(e.y.key);
                        self(self,e.y.key,code,depth+1);
                        visited.erase(e.y.key);
                    }
                    slots.pop_back();
                }
            };
            (void)neighbors;
            walk(walk,source,{},1);
        }
        return out;
    }
    // A second substitution. When a predicate occurs both in a question
    // and along its answer path, bind the same fresh variable on both sides.
    static std::vector<std::pair<Text,Text>> views(const Route& r) {
        std::vector<std::pair<Text,Text>> result{{r.query,r.path}};
        List query=split(r.query), path=split(r.path);
        for(auto& edge:path) {
            unsigned start=edge.front()=='-';
            auto word=edge.substr(start,edge.find(':')-start);
            if(word=="be") continue;
            for(auto& q:query) if(q==word) {
                auto old=edge;
                edge.replace(start,word.size(),"$");
                q="$";
                result.emplace_back(join(query),join(path));
                q=word; edge=old;
            }
        }
        return result;
    }
    static int similarity(const Text& input,const Text& learned) {
        if(input==learned) return 1000;
        auto a=split(input),b=split(learned);
        if(a.empty() || b.empty()) return 0;
        if((a.back()=="from" && b.back()=="to") || (a.back()=="to" && b.back()=="from")) return 0;
        if((input.find('$')!=Text::npos)!=(learned.find('$')!=Text::npos)) return 0;
        std::vector<int> dp(b.size()+1);
        for(auto& x:a) {
            int prev=0;
            for(unsigned j=1;j<=b.size();++j) {
                int old=dp[j];
                dp[j]=std::max(dp[j-1],dp[j]);
                if(x==b[j-1]) dp[j]=std::max(dp[j],prev+1);
                prev=old;
            }
        }
        int score=1800*dp.back()/int(a.size()+b.size());
        if(a.front()!=b.front()) score-=110;
        return std::max(0,score);
    }
    // Factor a teacher sentence into constants and references to nodes
    // on a grounded path. Require both endpoints so a new path supplies
    // the subject as well as the answer. A literal sentence cannot be
    // stored as the solution to a question.
    static Text explain(const Route& r,const Text& answer) {
        auto raw=lower(answer);
        Text code;
        unsigned used=0;
        if(raw.find_first_of("|^")!=Text::npos) return {};
        auto word=[](unsigned char x){return (x>='a' && x<='z') || (x>='0' && x<='9') || x>=128;};
        for(size_t k=0;k<raw.size();) {
            size_t best=0;
            unsigned pick=0;
            for(unsigned j=0;j<r.bindings.size();++j) {
                auto x=lower(r.bindings[j]);
                if(x.size()<=best || (k && word(raw[k-1])) || raw.compare(k,x.size(),x)) continue;
                if(k+x.size()<raw.size() && word(raw[k+x.size()])) continue;
                best=x.size(); pick=j;
            }
            if(best) {
                code+='^'; code+=char('0'+pick); k+=best;
                used|=1u<<pick;
            } else code+=answer[k++];
        }
        return (used&1) && (used&(1u<<(r.bindings.size()-1)))?code:"";
    }
    static Text render(const Text& code,const List& values) {
        Text out;
        for(size_t i=0;i<code.size();++i) {
            if(code[i]!='^') {out+=code[i]; continue;}
            if(++i==code.size() || unsigned(code[i]-'0')>=values.size())
                throw std::runtime_error("invalid answer slot");
            out+=values[code[i]-'0'];
        }
        return out;
    }
    static void put(std::ostream& out,const Text& x) {
        count(out,x.size());
        for(auto c:x) write(out,uint8_t(c));
    }
    static Text get(std::istream& in) {
        Text x(sizeOf(in,65536),' ');
        for(auto& c:x) c=char(read<uint8_t>(in));
        return x;
    }
public:
    uint64_t lessons() const { return examples; }
    std::string stats() const {
        std::map<std::vector<std::pair<Text,uint64_t>>,unsigned> classes;
        for(auto& [q,row]:counts) {
            uint64_t g=0;
            for(auto [p,n]:row) g=std::gcd(g,n);
            std::vector<std::pair<Text,uint64_t>> sig;
            for(auto [p,n]:row) sig.emplace_back(p,n/g);
            ++classes[sig];
        }
        std::ostringstream out;
        out<<"lessons="<<examples<<" grounded="<<grounded<<" unknown="<<negative
           <<" forms="<<counts.size()<<" exact_question_roles="<<classes.size();
        return out.str();
    }
    void teach(const Text& passage,const Text& question,const Text& answer) {
        auto routes=candidates(passage,question);
        std::set<std::pair<Text,Text>> programs;
        auto target=key(answer);
        bool absent=target=="unknown";
        unsigned maxSlots=0;
        std::set<std::pair<Text,Text>> frames;
        if(target.empty() || examples>=(1ull<<32)) throw std::invalid_argument("invalid lesson or lesson limit");
        for(auto& r:routes) {
            bool quote=key(r.quote)==target;
            if(!absent && key(r.answer)!=target && !quote) {
                auto frame=explain(r,answer);
                if(!frame.empty()) {
                    unsigned slots=unsigned(std::count(frame.begin(),frame.end(),'^'));
                    if(slots>maxSlots) {frames.clear(); maxSlots=slots;}
                    if(slots==maxSlots) frames.emplace(r.query,r.path+"|"+frame);
                }
                continue;
            }
            for(auto [q,path]:views(r))
                programs.emplace(q,absent?"?":quote?"!"+path:path);
        }
        if(programs.empty()) programs.swap(frames);
        for(auto& [q,p]:programs) ++counts[q][p];
        reader.teach(passage,question,answer);
        ++examples;
        negative+=absent;
        grounded+=!absent && !programs.empty();
    }
    Answer route(const Text& passage,const Text& question) const {
        Answer result;
        unsigned time=0;
        std::map<Text,std::vector<std::pair<int,const Row*>>> cache;
        for(auto& r:candidates(passage,question)) for(auto& [q,path]:views(r)) {
            auto [it,fresh]=cache.emplace(q,std::vector<std::pair<int,const Row*>>{});
            if(fresh) for(auto& [known,row]:counts) {
                int sim=similarity(q,known);
                if(sim>=500) it->second.emplace_back(sim,&row);
            }
            for(auto& [sim,row]:it->second) {
                uint64_t total=0;
                for(auto& p:*row) total+=p.second;
                if(sim<1000 && counts.count(q) && counts.at(q).count("?")) continue;
                for(auto& [program,hits]:*row) {
                    bool quote=program.front()=='!';
                    auto sep=program.find('|');
                    if(program.substr(0,sep)!=(quote?"!"+path:path)) continue;
                    if(sep!=Text::npos && sim<1000) continue;
                    int score=sim+int(80*hits/total);
                    if(q.find('$')!=Text::npos) score+=60;
                    if(score<690 || score<result.score || (score==result.score && r.time<=time)) continue;
                    result.score=score;
                    result.answer=sep!=Text::npos?render(program.substr(sep+1),r.bindings):
                                  quote?r.quote:r.answer;
                    result.proof=q+" -> "+program;
                    time=r.time;
                }
            }
        }
        return result;
    }
    Reader::Pick pick(const Text& passage,const Text& question) const {
        return reader.readSpan(passage,question);
    }
    Answer ask(const Text& passage,const Text& question) const {
        auto matched=route(passage,question);
        if(matched.score>=900) return matched;
        auto span=pick(passage,question);
        if(span.strength>=160 && span.gap>=36)
            return {span.phrase,"span_gap="+std::to_string(span.gap),span.strength};
        return matched;
    }
    void save(std::ostream& out) const {
        write(out,examples); write(out,grounded); write(out,negative);
        count(out,counts.size());
        for(auto& [q,row]:counts) {
            put(out,q); count(out,row.size());
            for(auto& [p,n]:row) { put(out,p); write(out,n); }
        }
        reader.save(out);
    }
    static Language load(std::istream& in) {
        Language lang;
        lang.examples=read<uint64_t>(in);
        lang.grounded=read<uint64_t>(in);
        lang.negative=read<uint64_t>(in);
        if(!lang.examples || lang.examples>(1ull<<32) || lang.negative>lang.examples ||
           lang.grounded>lang.examples-lang.negative) throw std::runtime_error("invalid language counts");
        auto n=sizeOf(in,lang.examples*4096*4);
        while(n--) {
            auto q=get(in);
            auto k=sizeOf(in,lang.examples*4096*4);
            if(q.empty() || !k || lang.counts.count(q)) throw std::runtime_error("invalid question");
            auto& row=lang.counts[q];
            while(k--) {
                auto p=get(in);
                auto v=read<uint64_t>(in);
                if(p.empty() || !v || v>lang.examples || !row.emplace(p,v).second)
                    throw std::runtime_error("invalid program");
            }
        }
        lang.reader=Reader::load(in,lang.examples);
        return lang;
    }
};
} // namespace world
