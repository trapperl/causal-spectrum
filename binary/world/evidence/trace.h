#pragma once
#include "../distilled.h"

namespace world {
// Private observation beside the frozen reader. No policy, labels, row IDs or
// cross-row state. The caller can discard this record without altering ask().
struct EvidenceTrace {
    using S=std::string;
    Language::Answer old;
    bool emitted=false;
    S candidate;
    unsigned begin=0,end=0,pass=0;
    int next=0;
    Partition::X x{};

    // Exactly the conversion in evaluate_distill.cpp. A literal "UNKNOWN"
    // can be an emission, so this rendering must never select the action.
    static S render(S s) {
        if(s.empty() || s=="UNKNOWN") return "-";
        for(auto& c:s) if(c=='\t' || c=='\n' || c=='\r') c=' ';
        return s;
    }

private:
    using D=Distilled;
    using Tokens=D::Tokens;
    // Inclusive token indices. Span punctuation belongs to the original
    // whitespace slice, not to the sequence used for spelling comparisons.
    struct Span {
        unsigned a,b;
        Span(const Tokens& v,const D::Guess& g):a(0),b(0) {
            while(a<v.size() && v[a].begin<g.begin) ++a;
            b=a;
            while(b<v.size() && v[b].end<g.end) ++b;
            if(b>=v.size() || v[a].begin!=g.begin || v[b].end!=g.end)
                throw std::logic_error("misaligned winner");
        }
        bool same(const Tokens& v,const Tokens& w,unsigned i,unsigned j) const {
            if(b-a!=j-i) return false;
            for(unsigned z=0;z<=b-a;++z) if(v[a+z].word!=w[i+z].word) return false;
            return true;
        }
    };
    // Keep original slices including attached punctuation. A punctuation-only
    // slice has no parsed token and stays in the current 165 sentence.
    template<class Keep>
    static S edit(const S& src,const Tokens& v,Keep keep) {
        S out;
        unsigned k=0,sentence=0;
        for(unsigned i=0;i<src.size();) {
            if(uint8_t(src[i])<=32) {++i;continue;}
            unsigned a=i;
            while(i<src.size() && uint8_t(src[i])>32) ++i;
            auto t=k<v.size() && v[k].begin<i ? &v[k++] : nullptr;
            if(t && (t->sentence!=sentence || t->begin<a || t->end>i))
                throw std::logic_error("misaligned edit");
            if(keep(sentence,t)) {
                if(!out.empty()) out+=' ';
                out.append(src,a,i-a);
            }
            if(t && t->stop==2) ++sentence;
        }
        if(k!=v.size()) throw std::logic_error("missing edit token");
        return out;
    }

    void probes(const D& d,const S& p,const S& q,const Tokens& v,Span win) {
        auto inBlock=[&](unsigned s) {
            return v[win.a].sentence<=s && s<=v[win.b].sentence;
        };
        struct Presence {bool block=false,other=false,outside=false;};
        std::map<S,Presence> locations;
        for(unsigned i=0;i<v.size();++i) {
            auto& loc=locations[v[i].word];
            if(!inBlock(v[i].sentence)) loc.outside=true;
            else {
                loc.block=true;
                if(i<win.a || i>win.b) loc.other=true;
            }
        }
        auto question=d.parse(q);
        std::set<S> seen;
        unsigned total=0,matched[4]{},outsideOnly=0,best[2]{};
        S remove[2];
        for(auto& t:question) if(seen.insert(t.word).second) {
            auto loc=locations[t.word];
            unsigned w=17-std::min(16u,D::lg(t.freq()));
            total+=w;
            bool any=loc.block || loc.outside;
            matched[0]+=w*any;
            matched[1]+=w*loc.block;
            matched[2]+=w*loc.other;
            matched[3]+=w*loc.outside;
            outsideOnly+=loc.outside && !loc.block;
            // Strict comparison retains the earliest occurrence in a tie.
            if(loc.other && w>best[0]) {best[0]=w; remove[0]=t.word;}
            if(!any && w>best[1]) {best[1]=w; remove[1]=t.word;}
        }
        if(!total) throw std::logic_error("winner without question");
        for(unsigned i=0;i<4;++i) x[18+i]=255*matched[i]/total;
        x[22]=D::cap(outsideOnly); x[23]=best[1];

        auto probe=[&](unsigned k,const S& passage,const S& query) {
            auto view=d.features(passage,query);
            auto guess=d.rank(view,passage);
            if(!guess.score) return;
            Span edited(view.v,guess);
            x[k]=1;
            x[k+1]=win.same(v,view.v,edited.a,edited.b);
            x[k+2]=guess.info[12]; // score / 512
            x[k+3]=guess.info[13]; // original span gap / 256
        };
        for(unsigned j=0;j<2;++j) {
            probe(24+j*4,edit(p,v,[&](unsigned s,auto){return inBlock(s)==(j==0);}),q);
            if(best[j]) probe(32+j*4,p,edit(q,question,[&](unsigned,auto t){
                return !t || t->word!=remove[j];
            }));
        }
    }

public:
    static EvidenceTrace read(const D& d,const S& p,const S& q) {
        EvidenceTrace t;
        S nearest;
        t.old=d.ask(p,q,&nearest);
        t.emitted=t.old.proof.rfind("distilled_bytes=",0)==0;

        auto view=d.features(p,q);
        auto& v=view.v;
        std::vector<D::SpanScore> spans;
        spans.reserve(v.size()*32);
        auto b=d.rank(view,p,&spans);
        t.begin=b.begin; t.end=b.end; t.candidate=b.span;
        t.pass=d.gate.empty()?Partition::scale:d.gate.predict(b.info)[1];
        bool emit=b.score && t.pass>=Partition::scale/2;
        S proof=emit?"distilled_bytes="+std::to_string(b.begin)+".."+std::to_string(b.end)+
                     " support="+std::to_string(t.pass):"distilled_abstain="+std::to_string(t.pass);
        if(t.emitted!=emit || t.old.proof!=proof || t.old.score!=b.score ||
           t.old.answer!=(emit?b.span:"UNKNOWN") || nearest!=b.nearest)
            throw std::logic_error("frozen decision mismatch");
        std::copy_n(b.info.begin(),16,t.x.begin());
        t.x[16]=D::cap(t.pass/256);
        if(!b.score) return t;
        if(b.end>p.size() || b.begin>=b.end || p.substr(b.begin,b.end-b.begin)!=b.span)
            throw std::logic_error("candidate byte mismatch");
        Span win(v,b);
        int rival=0;
        for(auto& s:spans) {
            if(s.first==win.a && s.last==win.b) continue;
            t.next=std::max(t.next,s.score);
            if(s.score>rival && !win.same(v,v,s.first,s.last)) rival=s.score;
        }
        if(t.next>b.score || D::cap((b.score-t.next)/256)!=b.info[13])
            throw std::logic_error("runner-up mismatch");
        t.x[17]=D::cap(rival/512);
        t.probes(d,p,q,v,win);
        return t;
    }
};
} // namespace world
