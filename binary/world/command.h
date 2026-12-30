#pragma once
#include "query.h"
#if defined(__linux__)
#include "grow/command.h"
#include "jepa/command.h"
#endif
#include <charconv>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace world {
namespace cli {
inline constexpr const char* usage =
    "world train OUT INPUT\n"
    "world resume IN OUT INPUT\n"
    "world info FILE\n"
    "world teach FILE|- OUT DEMOS.tsv|-\n"
    "world ask FILE PASSAGE QUESTION\n"
    "world ask6 FILE PASSAGE QUESTION\n"
    "world extract FILE PASSAGE QUESTION\n"
    "world distill BASE OUT DEMOS.tsv CODES.tsv|-\n"
    "world distill-flat BASE OUT DEMOS.tsv CODES.tsv|-\n"
    "world undistill FILE OUT\n"
    "world language FILE\n"
    "world next FILE PREFIX\n"
    "world predict FILE PREFIX\n"
    "world sample FILE PREFIX COUNT SEED\n"
    "world roles FILE\n"
    "world role FILE LEVEL EVENT_HEX\n"
    "world swap FILE LEVEL EVENT_HEX EVENT_HEX\n"
    "world ahead FILE PREFIX\n"
    "world block FILE PREFIX\n"
    "world aim FILE PREFIX GOAL_BYTE HORIZON ACTION1 ACTION2 ...\n"
    "world far FILE PREFIX\n"
    "world blend FILE PREFIX\n"
    "world events FILE PREFIX\n"
    "world aimfar FILE PREFIX GOAL_BYTE HORIZON ACTION1 ACTION2 ...\n"
    "world generate FILE PREFIX COUNT SEED\n"
    "world fill FILE PREFIX MASK BEAM SEED\n"
    "world plan FILE PREFIX GOAL_BYTE DELAY BEAM ACTION1 ACTION2 ...\n"
    "world probe FILE PREFIX REQUEST GOAL_BYTE COST ACTION1 ACTION2 ...\n"
    "world live FILE|-\n"
#if defined(__linux__)
    "world grow COMMAND ...\n"
    "world jepa COMMAND ...\n"
#endif
    "INPUT - reads raw stdin. PREFIX - continues saved history. Other prefixes start fresh.\n"
    "Bytes are hex pairs, . is empty, ?? hides a byte in MASK. COST uses 16777216 per unit.\n"
    "HORIZON counts bytes after the action. Use 1 through 8 for aim or 16, 32, 64 for aimfar.\n"
    "Live lines: learn HEX, next, predict, roles, sample COUNT SEED, ahead, block, far, blend, events, info, generate COUNT SEED, save OUT, reset, quit,\n"
    "aim GOAL_BYTE HORIZON ACTION1 ACTION2 ...,\n"
    "aimfar GOAL_BYTE HORIZON ACTION1 ACTION2 ...,\n"
    "plan GOAL_BYTE DELAY BEAM ACTION1 ACTION2 ...";

template<class T = size_t> inline T number(const std::string& s) {
    T n{};
    auto r = std::from_chars(s.data(),s.data()+s.size(),n);
    if (r.ec != std::errc() || r.ptr != s.data()+s.size())
        throw std::invalid_argument("expected a nonnegative integer");
    return n;
}
inline std::string hex(const Bytes& bytes) {
    constexpr char digit[] = "0123456789abcdef";
    std::string out;
    for (auto b : bytes) { out += digit[b>>4]; out += digit[b&15]; }
    return out;
}
inline std::vector<int> mask(const std::string& s) {
    if (s == ".") return {};
    if (s.empty() || s.size()%2) throw std::invalid_argument("expected hex pairs");
    std::vector<int> out;
    for (size_t j=0; j<s.size(); j+=2) {
        if (s.compare(j,2,"??") == 0) { out.push_back(-1); continue; }
        unsigned v;
        auto r = std::from_chars(s.data()+j,s.data()+j+2,v,16);
        if (r.ec != std::errc() || r.ptr != s.data()+j+2)
            throw std::invalid_argument("invalid hex byte");
        out.push_back(int(v));
    }
    return out;
}
inline Bytes bytes(const std::string& s) {
    auto v = mask(s);
    if (std::find(v.begin(),v.end(),-1) != v.end())
        throw std::invalid_argument("holes allowed only in mask");
    return Bytes(v.begin(),v.end());
}
inline uint8_t goalByte(const std::string& s) {
    auto target = bytes(s);
    if (target.size()!=1) throw std::invalid_argument("expected one goal byte");
    return target[0];
}
inline Dist goal(const std::string& s) {
    Dist u{};
    u[goalByte(s)] = UNIT;
    return u;
}
inline std::vector<Bytes> menu(int c,char** v,int first=7) {
    std::vector<Bytes> actions;
    for (int i=first; i<c; ++i) actions.push_back(bytes(v[i]));
    return actions;
}
inline std::string action(const Bytes& a) { return a.empty()?".":hex(a); }

inline void requireAhead(const Model& m) {
    if (!m.aheadBlocks()) throw std::invalid_argument("no multi-byte training yet (ahead_blocks=0)");
}
inline std::string blockLine(const Model& m,const State& s) {
    requireAhead(m);
    auto result=block(m,s);
    return "block="+hex(result.bytes)+" source="+result.source+
           " mass="+result.numerator.decimal()+" denominator=2^192";
}
inline std::string aheadLine(const Model& m,const State& s) {
    requireAhead(m);
    const auto laws=m.ahead(s);
    Bytes modes;
    for (const auto& p:laws)
        modes.push_back(uint8_t(std::max_element(p.begin(),p.end())-p.begin()));
    // Coordinate-wise modes need not form the likeliest joint continuation.
    std::ostringstream out;
    out << "clock=" << s.n << " unit=" << UNIT << " marginal_modes=" << hex(modes);
    for (size_t j=0;j<laws.size();++j)
        out << " h" << j+1 << '=' << hex({modes[j]}) << ':' << laws[j][modes[j]];
    return out.str();
}
inline constexpr std::array<size_t,3> farHorizons{16,32,64};
inline void requireEvents(const Model& m) {
    if (m.eventBytes()<65) throw std::invalid_argument("need at least 65 bytes of event training");
}
inline std::string eventsLine(const Model& m,const State& s) {
    requireEvents(m);
    return m.eventsText(s);
}
inline std::string farLine(const Model& m,const State& s,bool blend=false) {
    requireEvents(m);
    auto laws=m.far(s);
    if(blend) laws=Model::blend(laws,m.greedyFar(s));
    std::ostringstream out;
    out << "clock=" << s.n << " unit=" << UNIT;
    for (size_t j=0;j<farHorizons.size();++j) {
        const auto& p=laws[j];
        auto b=uint8_t(std::max_element(p.begin(),p.end())-p.begin());
        out << " h" << farHorizons[j] << '=' << hex({b}) << ':' << p[b];
    }
    return out.str();
}
inline std::string aimLine(const Model& m,const State& s,const std::string& target,
                           const std::string& horizon,const std::vector<Bytes>& actions,
                           bool distant=false) {
    if (actions.size()<2) throw std::invalid_argument(distant?
        "aimfar GOAL_BYTE HORIZON ACTION1 ACTION2 ...":"aim GOAL_BYTE HORIZON ACTION1 ACTION2 ...");
    auto b=goalByte(target);
    auto h=number(horizon);
    size_t index;
    if (distant) {
        auto it=std::find(farHorizons.begin(),farHorizons.end(),h);
        if (it==farHorizons.end()) throw std::invalid_argument("horizon must be 16, 32 or 64");
        requireEvents(m);
        index=size_t(it-farHorizons.begin());
    } else {
        if (h<1 || h>8) throw std::invalid_argument("horizon must be 1 through 8");
        requireAhead(m);
        index=h-1;
    }
    std::vector<size_t> rank(actions.size());
    std::iota(rank.begin(),rank.end(),size_t(0));
    std::vector<uint32_t> mass;
    for (const auto& a:actions) {
        auto branch=m.continued(s,a);
        mass.push_back(distant?m.far(branch)[index][b]:m.ahead(branch)[index][b]);
    }
    std::stable_sort(rank.begin(),rank.end(),[&](size_t i,size_t j){return mass[i]>mass[j];});
    bool tie=mass[rank[0]]==mass[rank[1]];
    std::ostringstream out;
    out << "winner=" << (tie?"tie":action(actions[rank[0]])) << " tie=" << tie
        << " goal=" << hex({b}) << " horizon=" << h << " unit=" << UNIT << " bounds=none";
    for (auto i:rank) out << " action=" << action(actions[i]) << " mass=" << mass[i];
    return out.str();
}

inline std::string top(const Dist& q) {
    std::array<int,256> order;
    std::iota(order.begin(),order.end(),0);
    std::partial_sort(order.begin(),order.begin()+8,order.end(),[&](int i,int j) {
        return q[i]==q[j]?i<j:q[i]>q[j];
    });
    std::ostringstream out;
    for (int j=0;j<8;++j) {
        auto b = uint8_t(order[j]);
        out << (j?",":"") << hex({b}) << ':' << q[b];
    }
    return out.str();
}
inline std::string roleStats(const Model& m) {
    std::ostringstream out;
    out<<"role_bytes="<<m.roleBytes()<<" discovery_per_level="<<RoleTree::sample;
    for(unsigned l=0;l<3;++l)
        out<<" | level="<<l+1<<" "<<m.modelRoles(l).stats();
    return out.str();
}
inline std::string prediction(const Model& m,const State& s) {
    auto original=m.forecast(s);
    auto r=m.activeRead(s);
    auto q=Model::integrate(original,r);
    std::ostringstream out;
    out<<"clock="<<s.n<<" unit="<<UNIT<<" top="<<top(q)
       <<" level="<<m.activeLevel(s)<<" role="<<r.role<<" support="<<r.support
       <<" quarters="<<r.quarters<<" adjusted="<<(original!=q);
    return out.str();
}
inline Bytes spelling(const std::string& raw,unsigned level) {
    Bytes x=bytes(raw);
    if(level<1 || level>3) throw std::invalid_argument("level must be 1, 2 or 3");
    if(x.size()<(1u<<level) || x.size()>(level==1?6:level==2?36:216))
        throw std::invalid_argument("event length out of range");
    return x;
}
inline std::string describeRole(const Model& m,unsigned level,const std::string& a,
                                const std::string* b=nullptr) {
    auto x=spelling(a,level);
    const auto& t=m.modelRoles(level-1);
    if(t.observations()<=RoleTree::sample) throw std::invalid_argument("event roles still learning");
    std::ostringstream out;
    out<<"level="<<level;
    auto left=m.wordId(level-1,x);
    if(!b) {
        auto r=t.read(x);
        out<<" word="<<left<<" path="<<t.path(x)
           <<" support="<<r.support<<" quarters="<<r.quarters
           <<" suffix="<<top(r.law[0])<<" with_role="<<top(r.law[3]);
    } else {
        auto y=spelling(*b,level);
        auto c=t.compare(left,m.wordId(level-1,y));
        out<<" role_a="<<t.role(x)<<" role_b="<<t.role(y)
           <<" pair_law="<<(!c.measured?"unknown":c.equal?"equal":"different")
           <<" count_a="<<c.na<<" count_b="<<c.nb;
        if(c.measured && !c.equal)
            out<<" witness="<<hex({uint8_t(c.witness>>8),uint8_t(c.witness)})
               <<" hits_a="<<c.a<<" hits_b="<<c.b;
    }
    return out.str();
}
inline std::string trace(const Model& m,const State& s) {
    auto f = m.explain(s);
    auto& d = m.discovery(s.lag(0));
    auto phrase = m.dictionary().expansion(f.phrase);
    std::ostringstream out;
    out << "clock=" << s.n << " unit=" << UNIT << " top=" << top(f.q)
        << " phrase=" << f.phrase << " length=" << phrase.size();
    if (phrase.size()>32) phrase.erase(phrase.begin(),phrase.end()-32);
    out << " tail=" << action(phrase) << " donor=" << f.donor
        << " support=" << m.classes().support(f.donor)
        << " exact=" << (f.exact>>8) << " coarse=" << (f.coarse>>8)
        << " variable=" << std::quoted(d.enabled()?d.variable().describe():"none")
        << " weights=";
    for (int i=0;i<ROUTES;++i) out << (i?",":"") << routeName[i] << ':' << f.weight[i];
    if (auto r=m.relation(s))
        out << " relation_delay=" << r->delay() << " relation_order=" << r->order()
            << " relation_support=" << r->support() << " relation_weight=" << f.relationWeight;
    if(f.address.period)
        out << " period=" << f.address.period << " slot=" << f.address.slot
            << " edit_trials=" << f.edit.n << " edit_hits=" << f.edit.hits
            << " target_register=" << f.edit.target << " source_register=" << f.edit.source
            << " origin=" << f.edit.bias << " candidate=" << f.edit.value;
    out << " match_length=" << f.recall.length << " matches=" << f.recall.matches
        << " nearest=" << f.recall.nearest << " copy_64=" << f.recall.mix.copy
        << " local_64=" << f.recall.mix.local << " protected=" << f.protectedRead;
    return out.str();
}
inline std::string info(const Model& m) {
    size_t active=0;
    for (unsigned j=0;j<=256;++j) active += m.discovery(j).enabled();
    auto& r = m.classes();
    std::ostringstream out;
    out << "observations=" << m.observations() << " clock=" << m.state().n
        << " learned_parts=" << m.dictionary().size()-257
        << " role_parts=" << r.parts() << " exact_roles=" << r.exactCount()
        << " coarse_roles=" << r.coarseCount() << " questions=" << r.questions().size()
        << " variables=" << active << " relations=" << m.relations()
        << " edit_candidates=" << m.editRules().rules() << " recall_examples=" << m.recallExamples()
        << " ahead_blocks=" << m.aheadBlocks() << " event_bytes=" << m.eventBytes();
    return out.str();
}
struct Loss {
    uint64_t count=0, bits=0;
    void observe(Model& m,uint8_t b) {
        auto q = m.learn(b);
        bits += (24u<<16)-log2q(q);
        ++count;
    }
    std::string report() const {
        return "added="+std::to_string(count)+" mean_bits_q16="+
               (count?std::to_string(bits/count):"na");
    }
};
inline void checkOutput(const std::string& out,const std::string& input) {
    namespace fs = std::filesystem;
    if (out.empty() || out=="-") throw std::invalid_argument("need an output path");
    if (fs::is_symlink(out+".part"))
        throw std::invalid_argument("checkpoint staging path is a symlink");
    if (input=="-") return;
    for (const auto& p : {out,out+".part"}) {
        if (fs::weakly_canonical(p)==fs::weakly_canonical(input) ||
            (fs::exists(p) && fs::exists(input) && fs::equivalent(p,input)))
            throw std::invalid_argument("use a separate output path");
    }
}
inline void train(Model& m,const std::string& out,const std::string& input) {
    checkOutput(out,input);
    std::ifstream file;
    if (input!="-") {
        file.open(input,std::ios::binary);
        if (!file) throw std::runtime_error("cannot open training input");
    }
#if defined(_WIN32)
    else if (_setmode(_fileno(stdin),_O_BINARY)==-1) throw std::runtime_error("stdin mode");
#endif
    std::istream& stream = input=="-"?std::cin:file;
    char c;
    Loss loss;
    while (stream.get(c)) loss.observe(m,uint8_t(c));
    if (stream.bad() || !stream.eof()) throw std::runtime_error("training read failed");
    m.store(out);
    std::cout << loss.report() << ' ' << info(m) << '\n';
}
inline std::string choice(const Plan& p,const std::vector<Bytes>& actions) {
    if (p.winner<0) return p.tie?"tie":"unknown";
    return action(actions[p.winner]);
}
inline std::string livePlan(const Model& m,std::istream& in) {
    std::string target,delay,beam,token;
    in >> target >> delay >> beam;
    std::vector<Bytes> actions;
    while (in >> token) actions.push_back(bytes(token));
    if (actions.size()<2) throw std::invalid_argument("plan GOAL_BYTE DELAY BEAM ACTION1 ACTION2 ...");
    auto p=plan(m,m.state(),actions,number(delay),goal(target),number(beam));
    std::ostringstream out;
    out << "winner=" << choice(p,actions) << " unit=" << UNIT << " bounds=search_only";
    for (size_t i=0; i<actions.size(); ++i) {
        auto& o=p.options[i];
        out << " action=" << action(actions[i]) << " lo=" << o.lo << " hi=" << o.hi
            << " omitted_ppm_max=" << o.omitted_ppm();
    }
    return out.str();
}
inline std::string answerLine(const Model& m,const std::string& facts,const std::string& question,bool old=false) {
    auto r=m.ask(facts,question,old);
    return r.answer+"\t"+r.proof+"\tscore="+std::to_string(r.score);
}
inline void teachRows(Model& m,const std::string& dest,const std::string& path) {
    checkOutput(dest,path);
    std::ifstream file;
    if(path!="-") {
        file.open(path);
        if(!file) throw std::runtime_error("cannot open lessons");
    }
    std::istream& src=path=="-"?std::cin:file;
    std::string line;
    unsigned n=0;
    while(std::getline(src,line)) {
        if(!line.empty() && line.back()=='\r') line.pop_back();
        std::istringstream fields(line);
        std::string id,story,q,a;
        if(line.size()>32768 || !std::getline(fields,id,'\t') ||
           !std::getline(fields,story,'\t') || !std::getline(fields,q,'\t') ||
           !std::getline(fields,a) || a.find('\t')!=std::string::npos ||
           id.empty() || story.empty() || q.empty() || a.empty())
            throw std::invalid_argument("expected id, evidence, question, answer at row "+std::to_string(n+1));
        m.teach(story,q,a); ++n;
    }
    if(!src.eof() || src.bad() || !n) throw std::invalid_argument("empty or unreadable lessons");
    m.store(dest);
    std::cout<<m.english().stats()<<" observations="<<m.observations()<<'\n';
}
inline int live(Model& m) {
    std::string line;
    while (std::getline(std::cin,line)) {
        try {
            std::istringstream in(line);
            std::string op, a, b, extra;
            in >> op;
            if (op=="ask" || op=="teach") {
                std::string answer;
                if(!(in>>std::quoted(a)>>std::quoted(b)) ||
                   (op=="teach" && !(in>>std::quoted(answer))) || (in>>extra))
                    throw std::invalid_argument("expected quoted evidence, question and optional lesson answer");
                if(op=="ask") std::cout<<answerLine(m,a,b)<<std::endl;
                else { m.teach(a,b,answer); std::cout<<m.english().stats()<<std::endl; }
                continue;
            }
            if (op=="plan") { std::cout << livePlan(m,in) << std::endl; continue; }
            if (op=="aim" || op=="aimfar") {
                in >> a >> b;
                std::vector<Bytes> actions;
                while (in >> extra) actions.push_back(bytes(extra));
                std::cout << aimLine(m,m.state(),a,b,actions,op=="aimfar") << std::endl;
                continue;
            }
            if (op=="save" || op=="learn" || op=="generate" || op=="sample") {
                if (!(in >> std::quoted(a))) throw std::invalid_argument("missing argument");
                if ((op=="generate" || op=="sample") && !(in >> b)) throw std::invalid_argument("missing seed");
            }
            if (in >> extra) throw std::invalid_argument("extra arguments");
            if (op=="quit") { std::cout << "bye" << std::endl; return 0; }
            if (op=="learn") {
                Loss loss;
                for (auto x : bytes(a)) loss.observe(m,x);
                std::cout << loss.report() << " clock=" << m.state().n;
            } else if (op=="next") std::cout << trace(m,m.state());
            else if (op=="predict") std::cout << prediction(m,m.state());
            else if (op=="roles") std::cout << roleStats(m);
            else if (op=="ahead") std::cout << aheadLine(m,m.state());
            else if (op=="block") std::cout << blockLine(m,m.state());
            else if (op=="far" || op=="blend") std::cout << farLine(m,m.state(),op=="blend");
            else if (op=="events") std::cout << eventsLine(m,m.state());
            else if (op=="info") std::cout << info(m);
            else if (op=="save") {
                checkOutput(a,"-"); m.store(a);
                std::cout << "saved";
            } else if (op=="reset") {
                m.boundary();
                std::cout << "clock=0 observations=" << m.observations();
            } else if (op=="generate" || op=="sample") {
                std::mt19937_64 rng(number<uint64_t>(b));
                std::cout << hex(generate(m,m.state(),number(a),rng,op=="sample"));
            } else throw std::invalid_argument("expected learn, ask, teach, next, predict, sample, roles, ahead, block, aim, far, blend, events, aimfar, info, generate, plan, save, reset or quit");
        } catch (const std::exception& e) {
            std::cout << "error " << e.what();
        }
        std::cout << std::endl;
    }
    if (std::cin.bad()) throw std::runtime_error("live read failed");
    return 0;
}
} // namespace cli

inline int command(int argc,char** argv) {
    using namespace cli;
#if defined(__linux__)
    if (argc>=2 && std::string(argv[1])=="grow")
        return ::world::grow::command(argc-2,argv+2);
    if (argc>=2 && std::string(argv[1])=="jepa")
        return ::world::jepa::command(argc-2,argv+2);
#endif
    if (argc<3) throw std::invalid_argument(usage);
    std::string op=argv[1], path=argv[2];
    if (op=="train" && argc==4) {
        Model m;
        train(m,path,argv[3]);
    } else if ((op=="distill" || op=="distill-flat") && argc==6) {
        for(int i:{2,4,5}) checkOutput(argv[3],argv[i]);
        auto m=Model::open(path);
        std::ifstream data(argv[4]),codes;
        bool extra=std::string(argv[5])!="-";
        if(extra) codes.open(argv[5]);
        if(!data || (extra && !codes)) throw std::invalid_argument("missing distillation inputs");
        m.distill(data,extra?&codes:nullptr,op=="distill");
        m.store(argv[3]);
        std::cout<<m.student().stats()<<'\n';
    } else if (op=="undistill" && argc==4) {
        checkOutput(argv[3],path);
        auto m=Model::open(path);
        m.removeStudent();
        m.store(argv[3]);
    } else if (op=="extract" && argc==5) {
        auto r=Model::open(path).student().ask(argv[3],argv[4]);
        std::cout<<r.answer<<'\t'<<r.proof<<"\tscore="<<r.score<<'\n';
    } else if ((op=="ask" || op=="ask6") && argc==5) {
        std::cout<<answerLine(Model::open(path),argv[3],argv[4],op=="ask6")<<'\n';
    } else if (op=="language" && argc==3) {
        auto m=Model::open(path);
        std::cout<<m.english().stats()<<'\n';
        if(m.student().ready()) std::cout<<m.student().stats()<<'\n';
    } else if (op=="teach" && argc==5) {
        checkOutput(argv[3],path);
        auto m=path=="-"?Model{}:Model::open(path);
        teachRows(m,argv[3],argv[4]);
    } else if (op=="live" && argc==3) {
        auto m=path=="-"?Model{}:Model::open(path);
        return live(m);
    } else if (op=="resume" && argc==5) {
        checkOutput(argv[3],path);
        auto m=Model::open(path);
        train(m,argv[3],argv[4]);
    } else if (op=="roles" && argc==3) {
        std::cout << roleStats(Model::open(path)) << '\n';
    } else if ((op=="role" && argc==5) || (op=="swap" && argc==6)) {
        std::string other=argc==6?argv[5]:"";
        std::cout << describeRole(Model::open(path),number<unsigned>(argv[3]),argv[4],
                                  argc==6?&other:nullptr) << '\n';
    } else if (op=="info" && argc==3) {
        std::cout << info(Model::open(path)) << '\n';
    } else {
        if (!(((op=="next" || op=="predict" || op=="ahead" || op=="block" || op=="far" || op=="blend" || op=="events") && argc==4) ||
              ((op=="generate" || op=="sample") && argc==6) || ((op=="aim" || op=="aimfar") && argc>=8) ||
              (op=="fill" && argc==7) || ((op=="plan" || op=="probe") && argc>=9)))
            throw std::invalid_argument(usage);
        auto m=Model::open(path);
        State s=std::string(argv[3])=="-"?m.state():m.continued(m.start(),bytes(argv[3]));
        if (op=="next") std::cout << trace(m,s) << '\n';
        else if (op=="predict") std::cout << prediction(m,s) << '\n';
        else if (op=="ahead") std::cout << aheadLine(m,s) << '\n';
        else if (op=="block") std::cout << blockLine(m,s) << '\n';
        else if (op=="far" || op=="blend") std::cout << farLine(m,s,op=="blend") << '\n';
        else if (op=="events") std::cout << eventsLine(m,s) << '\n';
        else if (op=="aim" || op=="aimfar")
            std::cout << aimLine(m,s,argv[4],argv[5],menu(argc,argv,6),op=="aimfar") << '\n';
        else if (op=="generate" || op=="sample") {
            std::mt19937_64 rng(number<uint64_t>(argv[5]));
            std::cout << hex(generate(m,s,number(argv[4]),rng,op=="sample")) << '\n';
        } else if (op=="fill") {
            std::mt19937_64 rng(number<uint64_t>(argv[6]));
            auto p=complete(m,s,mask(argv[4]),number(argv[5]));
            auto omitted=p.omitted_ppm();
            std::cout << "best=" << action(p.best) << " sample=" << action(p.draw(rng))
                      << " retained_ppm_min=" << 1000000-omitted << " omitted_ppm_max=" << omitted << '\n';
        } else if (op=="plan") {
            auto actions=menu(argc,argv);
            auto p=plan(m,s,actions,number(argv[5]),goal(argv[4]),number(argv[6]));
            std::cout << "unit=" << UNIT << " bounds=search_only forecasts=" << p.forecasts
                      << " exact_reuses=" << p.reused << '\n';
            for (size_t i=0; i<actions.size(); ++i) {
                auto& option=p.options[i];
                std::cout << "action=" << action(actions[i]) << " lo=" << option.lo
                          << " hi=" << option.hi << " omitted_ppm_max=" << option.omitted_ppm() << '\n';
            }
            auto q=distinguish(p.options[0],p.options[1]);
            std::cout << "first_pair_yes=" << action(q.yes) << " tv_lo=" << q.lo << " tv_hi=" << q.hi
                      << "\nwinner=" << choice(p,actions) << '\n';
        } else {
            auto actions=menu(argc,argv);
            auto r=probe(m,s,bytes(argv[4]),actions,goal(argv[5]),number<uint32_t>(argv[6]));
            std::cout << "unit=" << UNIT << " top=" << top(r.observation)
                      << " fixed_action=" << action(actions[r.fixed]) << " blind=" << r.blind
                      << " informed=" << r.informed << " gain=" << r.gain
                      << " exact_gain=" << r.gainNumerator.decimal() << '/' << r.den.decimal()
                      << " net=" << r.net << " worthwhile=" << (r.worthwhile?"yes":"no") << '\n';
        }
    }
    return 0;
}
} // namespace world
