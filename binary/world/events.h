#pragma once
#include "parts.h"
#include <deque>
#include <numeric>
#include <sstream>

namespace world {

// Online event boundaries. No delimiter, episode clock or future bytes.
// A layer can close only when its child closes. Continue through child
// endings with a reliable next byte, stop at branching or sparse evidence.
class Events {
public:
    using Laws=std::array<Dist,3>;
private:
    static constexpr unsigned cap=8192, keep=24;
    using Outcomes=std::array<uint8_t,3>;
    using Rows3=std::array<Row,3>;
    static void require(bool ok) {
        if(!ok) throw std::runtime_error("invalid event evidence");
    }
    static uint32_t name(const Parts& p,uint32_t part,unsigned length) {
        return p.within(p.atMost(part,length),cap);
    }
    static void saveMarks(std::ostream& out,const EventStack& marks) {
        for(auto& m:marks) {
            write(out,m.id); write(out,m.word); write(out,m.age); write(out,m.span);
            write(out,m.open); write(out,m.children); write(out,m.last);
        }
    }
    static EventStack loadMarks(std::istream& in,const Parts& p) {
        EventStack a{};
        unsigned max=1,min=1,lowerAge=0;
        for(auto& m:a) {
            m.id=read<uint32_t>(in); m.word=read<uint16_t>(in);
            m.age=read<uint16_t>(in); m.span=read<uint16_t>(in);
            m.open=read<uint8_t>(in); m.children=read<uint8_t>(in); m.last=read<uint8_t>(in);
            require(m.id<p.size() && m.id<=cap && m.open<6 && m.age<6*max);
            require(m.age>=lowerAge+m.open*min && m.age<=lowerAge+m.open*max);
            lowerAge=m.age;
            if(m.id) require(m.children>=2 && m.children<=6 &&
                    m.span>=min*m.children && m.span<=max*m.children && p.depth(m.id)<=m.span);
            else require(!m.children && !m.span && !m.word && !m.last);
            max*=6; min*=2;
        }
        return a;
    }
    struct Symbols {
        using Counts=std::map<uint16_t,uint64_t>;
        std::map<uint16_t,std::array<Counts,3>> table;
        std::array<uint16_t,4> last{};
        uint64_t closed=0, whole=0;
        void finish(uint16_t id,bool full) {
            ++closed;
            whole+=full;
            for(unsigned j=0;j<3;++j) {
                auto from=last[(1u<<j)-1];
                if(!from || !id) continue;
                ++table[from][j][id];
                ++table[0][j][id];
            }
            for(unsigned j=3;j;--j) last[j]=last[j-1];
            last[0]=id;
        }
        uint32_t guess(uint32_t id,unsigned j) const {
            auto i=table.find(uint16_t(id));
            if(i==table.end()) return 0;
            uint64_t best=0;
            uint32_t answer=0;
            for(auto [k,n]:i->second.at(j)) if(n>best) { best=n; answer=k; }
            return answer;
        }
        // One exact signature over three different questions. A zero
        // support question never licenses an equivalence.
        using Signature=std::vector<std::pair<uint32_t,uint64_t>>;
        static Signature signature(const std::array<Counts,3>& c) {
            Signature v;
            for(unsigned j=0;j<3;++j) {
                uint64_t g=0,total=0;
                for(auto [id,n]:c[j]) { g=std::gcd(g,n); total+=n; }
                if(total<4) return {};
                for(auto [id,n]:c[j]) v.emplace_back((j<<16)|id,n/g);
            }
            return v;
        }
        void report(std::ostream& out) const {
            std::map<Signature,unsigned> roles;
            unsigned eligible=0;
            for(auto& [id,c]:table) if(id) {
                auto sig=signature(c);
                if(sig.empty()) continue;
                ++roles[sig]; ++eligible;
            }
            out<<" seen="<<closed<<" whole="<<whole<<" eligible="<<eligible
               <<" exact_roles="<<roles.size();
        }
        void save(std::ostream& out) const {
            write(out,closed); write(out,whole);
            for(auto x:last) write(out,x);
            count(out,table.size());
            for(auto& [id,c]:table) {
                write(out,id);
                for(auto& row:c) {
                    count(out,row.size());
                    for(auto [k,n]:row) { write(out,k); write(out,n); }
                }
            }
        }
        void load(std::istream& in,unsigned limit,uint64_t bytes) {
            closed=read<uint64_t>(in); whole=read<uint64_t>(in);
            require(whole<=closed && closed<=bytes);
            for(auto& x:last) { x=read<uint16_t>(in); require(x<=limit); }
            auto n=sizeOf(in,limit+1);
            std::array<Counts,3> sums;
            while(n--) {
                auto id=read<uint16_t>(in);
                require(id<=limit && !table.count(id));
                auto& c=table[id];
                for(unsigned j=0;j<3;++j) {
                    auto k=sizeOf(in,limit);
                    while(k--) {
                        auto key=read<uint16_t>(in); auto v=read<uint64_t>(in);
                        require(key && key<=limit && v && v<=closed && !c[j].count(key));
                        c[j][key]=v;
                        if(id) { auto& t=sums[j][key]; require(t<=closed-v); t+=v; }
                    }
                }
            }
            if(!table.empty()) require(table.count(0) && table.at(0)==sums);
        }
    };
    // Whole spellings are distinct from suffix labels. The first cap
    // spellings at each level keep stable IDs. Zero is an escape, never
    // a shared category for different unrepresented byte strings.
    struct Words {
        std::map<Bytes,uint16_t> ids;
        std::vector<Bytes> bytes{Bytes{}};
        Symbols transitions;
        static Bytes spelling(const State& s,unsigned n) {
            Bytes b(n);
            for(unsigned j=0;j<n;++j) b[j]=uint8_t(s.lag(n-1-j));
            return b;
        }
        uint16_t lookup(const State& s,unsigned n) const {
            auto it=ids.find(spelling(s,n));
            return it==ids.end()?0:it->second;
        }
        void add(const State& s,EventMark& m) {
            if(!m.word && ids.size()<cap) {
                m.word=uint16_t(bytes.size());
                bytes.push_back(spelling(s,m.span));
                ids.emplace(bytes.back(),m.word);
            }
            transitions.finish(m.word,m.word!=0);
        }
        void save(std::ostream& out) const {
            count(out,ids.size());
            for(size_t j=1;j<bytes.size();++j) {
                write(out,uint8_t(bytes[j].size()));
                for(auto b:bytes[j]) write(out,b);
            }
            transitions.save(out);
        }
        void load(std::istream& in,uint64_t seen,unsigned lo,unsigned hi) {
            auto n=sizeOf(in,cap);
            for(unsigned j=1;j<=n;++j) {
                unsigned span=read<uint8_t>(in);
                require(span>=lo && span<=hi);
                Bytes b(span);
                for(auto& v:b) v=read<uint8_t>(in);
                require(ids.emplace(b,uint16_t(j)).second);
                bytes.push_back(std::move(b));
            }
            transitions.load(in,unsigned(n),seen);
        }
    };
    // Short empirical histories keep the cost of detailed addresses
    // bounded. They never mix the spelling of distinct suffix IDs.
    struct Recent {
        std::vector<Outcomes> data;
        unsigned next=0;
        void add(const Outcomes& y) {
            if(data.size()<keep) data.push_back(y);
            else { data[next]=y; next=(next+1)%keep; }
        }
        void read(Laws& laws) const {
            Rows3 hist;
            for(auto& y:data) for(int h=0;h<3;++h) hist[h].add(y[h]);
            for(int h=0;h<3;++h) {
                auto& r=hist[h];
                laws[h]=r.law(laws[h],0,4+3*unsigned(r.hits.size()));
            }
        }
    };
    struct Origin {
        uint32_t part;
        EventStack marks;
    };
    uint64_t seen=0, completed=0;
    std::array<Symbols,3> levels;
    std::array<Words,3> words;
    std::deque<Origin> waiting;
    std::map<uint32_t,Recent> recent;
    std::map<uint32_t,Rows3> shared;

    static unsigned age(const EventMark& m) { return std::min<unsigned>(m.age,31); }
    static uint32_t detail(unsigned i,const EventMark& m) {
        return ((i+1)<<20)|(m.id<<5)|age(m);
    }
    // Two partial observations of the same event, conditioned on age.
    static uint32_t view(unsigned i,const EventMark& m,unsigned j) {
        unsigned field=j?m.last:std::min<unsigned>(m.span,64);
        return ((1+2*i+j)<<16)|(field<<5)|age(m);
    }
    static void observe(Rows3& rows,const Outcomes& y) {
        for(int h=0;h<3;++h) rows[h].add(y[h]);
    }
    static void smooth(Laws& q,const Rows3& rows,unsigned trust) {
        for(int h=0;h<3;++h) q[h]=rows[h].law(q[h],0,trust);
    }
    void commit(const Origin& o,const Outcomes& y,const Parts& parts) {
        ++completed;
        uint32_t byte=parts.atMost(o.part,1);
        observe(shared[byte],y);
        auto pair=parts.atMost(o.part,2);
        if(pair>256) recent[pair].add(y);
        if(o.part!=pair) recent[o.part].add(y);
        for(unsigned i=0;i<3;++i) {
            auto& m=o.marks[i];
            if(!m.id) continue;
            recent[detail(i,m)].add(y);
            for(unsigned j=0;j<2;++j) observe(shared[view(i,m,j)],y);
        }
    }
public:
    // Called once just after the actual or imagined byte is appended.
    // Inference changes only the branch's stack.
    void advance(State& s,const Parts& parts,bool fixed=false) const {
        for(auto& m:s.events) ++m.age;
        uint32_t child=s.lag(0)+1;
        for(unsigned i=0;i<3;++i) {
            auto& m=s.events[i];
            if(++m.open<2) break;
            const auto& row=parts.row(child);
            unsigned peak=0;
            for(auto [b,n]:row.hits) peak=std::max(peak,n);
            bool stop=fixed?m.open>=3:(row.n>=8?2u*peak<row.n:m.open>=3);
            if(!stop && m.open<6) break;
            m.children=m.open; m.open=0;
            m.span=m.age; m.age=0;
            child=m.id=name(parts,s.part,m.span);
            m.last=uint8_t(s.lag(0));
            m.word=words[i].lookup(s,m.span);
        }
    }
    void learn(State& s,const Parts& parts,bool fixed=false) {
        ++seen;
        advance(s,parts,fixed);
        for(unsigned i=0;i<3;++i) if(!s.events[i].age) {
            auto& m=s.events[i];
            levels[i].finish(uint16_t(m.id),parts.depth(m.id)==m.span);
            words[i].add(s,m);
        }
        if(waiting.size()==64) {
            commit(waiting.front(),{uint8_t(s.lag(48)),uint8_t(s.lag(32)),uint8_t(s.lag(0))},parts);
            waiting.pop_front();
        }
        waiting.push_back({parts.within(s.part,32768),s.events});
    }
    void reset() {
        waiting.clear();
        for(auto& level:levels) level.last.fill(0);
        for(auto& w:words) w.transitions.last.fill(0);
    }
    uint64_t bytes() const { return seen; }
    uint32_t guess(unsigned i,uint32_t id,unsigned j) const {
        return levels.at(i).guess(id,j);
    }
    uint32_t wordGuess(unsigned i,uint32_t id,unsigned j) const {
        return words.at(i).transitions.guess(id,j);
    }
    unsigned vocabulary(unsigned i) const { return unsigned(words.at(i).ids.size()); }
    uint16_t wordId(unsigned i,const Bytes& x) const {
        auto& ids=words.at(i).ids;
        auto it=ids.find(x);
        return it==ids.end()?0:it->second;
    }
    const Bytes& word(unsigned i,unsigned id) const {
        return words.at(i).bytes.at(id);
    }
    std::string describe(const State& s,const Parts& p) const {
        std::ostringstream out;
        for(unsigned i=0;i<3;++i) {
            auto& m=s.events[i];
            if(i) out<<" | ";
            out<<"level="<<i+1<<" id="<<m.id<<" span="<<m.span<<" label_bytes="<<p.depth(m.id)
               <<" children="<<unsigned(m.children)<<" age="<<m.age;
            out<<" word="<<m.word<<" vocab="<<words[i].ids.size();
            for(unsigned j=0;j<3;++j) {
                unsigned v=guess(i,m.id,j);
                out<<" label"<<(1<<j)<<"="<<(v?v:guess(i,0,j));
                unsigned w=wordGuess(i,m.word,j);
                out<<" next"<<(1<<j)<<"=";
                static constexpr char hex[]="0123456789abcdef";
                auto& seq=word(i,w?w:wordGuess(i,0,j));
                if(seq.empty()) out<<'-';
                for(auto b:seq) out<<hex[b>>4]<<hex[b&15];
            }
            levels[i].report(out);
        }
        return out.str();
    }

    Laws forecast(const State& s,const Parts& parts,int mode) const {
        Laws base;
        base.fill(parts.row(0).law(uniform(),0,16));
        auto it=shared.find(s.lag(0)+1);
        if(it!=shared.end()) smooth(base,it->second,32);
        auto apply=[&](Laws& q,uint32_t id) {
            auto slot=recent.find(id);
            if(slot!=recent.end()) slot->second.read(q);
        };
        auto suffix=parts.within(s.part,32768), pair=parts.atMost(suffix,2);
        if(pair>256) apply(base,pair);
        if(suffix!=pair) apply(base,suffix);
        Laws sums{};
        unsigned weight=4;
        for(unsigned h=0;h<3;++h) for(unsigned b=0;b<256;++b) sums[h][b]=4*base[h][b];
        for(unsigned i=0;i<3 && mode!=1;++i) {
            if(i && mode==3) break;
            auto& m=s.events[i];
            if(!m.id) continue;
            auto privateLaw=base;
            apply(privateLaw,detail(i,m));
            for(unsigned j=0;j<2;++j) {
                auto q=privateLaw;
                if(mode!=2) {
                    auto col=shared.find(view(i,m,j));
                    if(col!=shared.end()) smooth(q,col->second,32+col->second[0].n/2);
                }
                for(unsigned h=0;h<3;++h) for(unsigned b=0;b<256;++b) sums[h][b]+=q[h][b];
                ++weight;
            }
        }
        for(unsigned h=0;h<3;++h)
            base[h]=apportion(uint64_t(weight)*UNIT,[&](unsigned b){return sums[h][b];},true);
        return base;
    }
    void save(std::ostream& out,const State& s) const {
        write(out,seen); write(out,completed); saveMarks(out,s.events);
        for(auto& l:levels) l.save(out);
        for(auto& w:words) w.save(out);
        write(out,uint8_t(waiting.size()));
        for(auto& o:waiting) { write(out,o.part); saveMarks(out,o.marks); }
        count(out,recent.size());
        for(auto& [id,r]:recent) {
            write(out,id); write(out,uint8_t(r.data.size())); write(out,uint8_t(r.next));
            for(auto& triple:r.data) for(auto b:triple) write(out,b);
        }
        count(out,shared.size());
        for(auto& [id,rows]:shared) {
            write(out,id);
            for(auto& r:rows) r.save(out);
        }
    }
    static Events load(std::istream& in,State& s,const Parts& parts,uint64_t total) {
        Events e;
        e.seen=read<uint64_t>(in); e.completed=read<uint64_t>(in);
        require(e.seen && e.seen<=total && e.completed<=e.seen);
        s.events=loadMarks(in,parts);
        unsigned limit=unsigned(std::min<size_t>(parts.size()-1,cap));
        for(auto& level:e.levels) level.load(in,limit,e.seen);
        unsigned lo=2,hi=6;
        for(unsigned i=0;i<3;++i) {
            auto& w=e.words[i];
            w.load(in,e.seen,lo,hi);
            require(w.transitions.closed==e.levels[i].closed &&
                    s.events[i].word<w.bytes.size());
            lo*=2; hi*=6;
        }
        unsigned n=read<uint8_t>(in);
        require(n==std::min<uint64_t>({e.seen,s.n,64}) && e.completed<=e.seen-n);
        for(unsigned i=0;i<n;++i) {
            auto part=read<uint32_t>(in);
            require(part && part<=32768 && part<parts.size());
            e.waiting.push_back({part,loadMarks(in,parts)});
            for(unsigned j=0;j<3;++j)
                require(e.waiting.back().marks[j].word<e.words[j].bytes.size());
        }
        auto nr=sizeOf(in,32768+3*cap*32);
        while(nr--) {
            auto id=read<uint32_t>(in); auto size=read<uint8_t>(in),next=read<uint8_t>(in);
            require(id && !e.recent.count(id) && size && size<=keep && size<=e.completed
                && next<keep && (size==keep || next==0));
            auto& r=e.recent[id]; r.next=next; r.data.resize(size);
            for(auto& t:r.data) for(auto& b:t) b=read<uint8_t>(in);
        }
        auto nc=sizeOf(in,256+6*8192);
        while(nc--) {
            auto id=read<uint32_t>(in);
            require(id && !e.shared.count(id));
            for(auto& r:e.shared[id]) r=Row::load(in);
        }
        return e;
    }
};
} // namespace world
