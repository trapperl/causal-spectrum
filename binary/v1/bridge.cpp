// Lets Astra's independent checks talk to the real engine. It translates field
// names only: every number below comes from Memory, share() or swap_rule().
#include <cstdlib>
#include "memory.h"
using namespace v1;

struct Json {  // whole numbers, text, true/false/null, lists, objects
    enum { Null, Bool, Int, Text, List, Object } kind = Null;
    i64 i = 0;
    std::string s;
    std::vector<Json> v;
    std::vector<std::pair<std::string, Json>> o;
    const Json& operator[](const char* k) const {
        for (auto& e : o) if (e.first == k) return e.second;
        throw std::runtime_error(std::string("missing ") + k);
    }
    std::vector<int> ints() const { std::vector<int> r; for (auto& x : v) r.push_back(int(x.i)); return r; }
};
struct Parse {
    const std::string& t; size_t p = 0;
    void ws() { while (p < t.size() && isspace((unsigned char)t[p])) ++p; }
    char need(char c) { ws(); if (p >= t.size() || t[p] != c) throw std::runtime_error("bad JSON"); return t[p++]; }
    bool take(char c) { ws(); if (p < t.size() && t[p] == c) { ++p; return true; } return false; }
    std::string text() {
        need('"'); std::string s;
        while (p < t.size() && t[p] != '"') { if (t[p] == '\\') ++p; s += t.at(p++); }
        need('"'); return s;
    }
    Json value() {
        ws(); Json j; char c = t.at(p);
        if (c == '"') { j.kind = Json::Text; j.s = text(); }
        else if (c == '[') { ++p; j.kind = Json::List; if (!take(']')) { do j.v.push_back(value()); while (take(',')); need(']'); } }
        else if (c == '{') { ++p; j.kind = Json::Object; if (!take('}')) { do { auto k = text(); ws(); need(':'); j.o.push_back({k, value()}); } while (take(',')); need('}'); } }
        else if (!t.compare(p, 4, "true")) { p += 4; j.kind = Json::Bool; j.i = 1; }
        else if (!t.compare(p, 5, "false")) { p += 5; j.kind = Json::Bool; }
        else if (!t.compare(p, 4, "null")) p += 4;
        else { j.kind = Json::Int; size_t n; j.i = std::stoll(t.substr(p, 24), &n); p += n; }
        return j;
    }
};
std::string str(i128 x) {
    if (!x) return "0";
    std::string s; bool neg = x < 0; if (neg) x = -x;
    while (x) { s += char('0' + int(x % 10)); x /= 10; }
    if (neg) s += '-';
    return {s.rbegin(), s.rend()};
}
std::string put(Frac f) { return "[" + str(f.a) + "," + str(f.b) + "]"; }
std::string put(int x) { return std::to_string(x); }
std::string put(i64 x) { return std::to_string(x); }
std::string put(uint32_t x) { return std::to_string(x); }
template<class T> std::string put(const std::vector<T>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + put(v[i]);
    return s + "]";
}

struct Session {
    // Fixed routing for the public fixture: one unsplit row per key.
    Memory m;
    static constexpr const char* rig[3] = {"rig 0", "rig 1", "rig 2"};
    static constexpr const char* pen[2] = {"pen 0", "pen 1"};
    void fresh() {
        m = Memory();
        for (auto s : rig) m.add(Law(s, 2, {}));
        for (auto s : pen) m.add(Law(s, 2, {}));
        m.add(Law("label", 2, {}));
        for (auto s : pen) m.loans.push_back({m.find(s), m.find(rig[0]), {}, true});
    }
    bool observe(const Json& e) {
        bool ink = e["source"].s == "pen";
        int key = int(e["key"].i), turn = e["turn"].kind == Json::Null ? -1 : int(e["turn"].i);
        if (!m.observe({e["id"].i, m.find(ink ? pen[key] : rig[key]), {}, turn})) return false;
        if (ink && turn >= 0) m["label"].learn(nullptr, key);
        return true;
    }
    std::string query(int goal, const std::vector<int>& legal) {
        auto n = [&](const char* s) { auto& l = m[s]; return std::vector<uint32_t>(l.n.begin(), l.n.begin() + 2); };
        auto p = [&](const char* s) { return m.exact(m.find(s), {}); };
        std::vector<std::vector<uint32_t>> rn, pn;
        Row left, ink, names;
        std::vector<Row> joint;
        std::vector<int> at;
        for (auto s : rig) { rn.push_back(n(s)); left.push_back(p(s)[0]); }
        int act = -1;
        for (int k : legal) {
            if (act < 0) { act = k; continue; }
            Frac a = p(rig[k])[goal], b = p(rig[act])[goal];
            if (b < a || (a == b && k < act)) act = k;
        }
        Row label = p("label");
        for (int k = 0; k < 2; ++k) {
            pn.push_back(n(pen[k]));
            Row r = p(pen[k]);
            ink.push_back(r[0]);
            at.push_back(r[0] < r[1] ? 11 : 9);
            joint.push_back({label[k] * r[0], label[k] * r[1]});
        }
        for (int v = 0; v < 2; ++v) names.push_back(joint[0][v] / (joint[0][v] + joint[1][v]));
        return "{\"rig\":" + put(rn) + ",\"pen\":" + put(pn) + ",\"rig_left\":" + put(left) +
               ",\"action\":" + put(act) + ",\"donor_ids\":" + put(m.donors(m.find(pen[0]))) +
               ",\"pen_left\":" + put(ink) + ",\"draw_x\":" + put(at) + ",\"joint\":" + put(joint) +
               ",\"name_zero\":" + put(names) + "}";
    }
};
std::string two(const Row& r) { return put(std::vector<Frac>(r)); }

int main() {
    Session s;
    s.fresh();
    const char* dir = std::getenv("V1_AUDIT_DIR");
    std::string line;
    while (std::getline(std::cin, line)) {
        Json r = Parse{line}.value();
        std::string op = r["op"].s, out = "{\"ok\":true}";
        auto file = [&] {
            std::string slot = r["slot"].s;
            if (!dir || slot.empty() || slot.find_first_of("/.") != std::string::npos)
                throw std::runtime_error("bad slot");
            return std::string(dir) + "/" + slot;
        };
        if (op == "new") s.fresh();
        else if (op == "observe") { if (!s.observe(r["event"])) out = "{\"ok\":false}"; }
        else if (op == "observe_many") { for (auto& e : r["events"].v) if (!s.observe(e)) out = "{\"ok\":false}"; }
        else if (op == "link") for (auto& b : s.m.loans) b.on = r["enabled"].i;
        else if (op == "save") s.m.save(file());
        else if (op == "load") s.m = Memory::load(file());
        else if (op == "query") out = s.query(int(r["goal"].i), r["legal"].ints());
        else if (op == "context") {
            Bank bank;
            auto own = r["child_ids"].ints();
            for (auto& d : r["donors"].v) {
                bool ok = d["action"].i == r["action"].i &&
                          std::find(own.begin(), own.end(), int(d["original"].i)) == own.end();
                bool source = false;
                for (auto& q : r["sources"].v) source |= q.s == d["source"].s;
                if (ok && source)
                    for (int v = 0; v < 2; ++v) bank.add(int(d["pattern"].i), v, d["counts"].v[v].i);
            }
            auto b = r["base"].ints(), c = r["child"].ints();
            int empty;
            Row parent = share(bank, int(r["pattern"].i), {Frac(b[0], b[0] + b[1]), Frac(b[1], b[0] + b[1])}, empty);
            Row q = v1::blend(std::vector<i64>{c[0], c[1]}, parent);
            out = "{\"empty_views\":" + put(empty) + ",\"parent\":" + two(parent) + ",\"forecast\":" + two(q) + "}";
        } else if (op == "roles") {
            std::vector<Menu> t;
            for (auto& state : r["rows"].v) {
                Menu m;
                for (auto& row : state.v) {
                    std::vector<Edge> e;
                    for (auto& x : row.v) e.push_back({{int(x.v[0].i), int(x.v[1].i)}, int(x.v[2].i), x.v[3].i});
                    m.push_back(e);
                }
                t.push_back(m);
            }
            Roles a = swap_rule(t, int(r["horizon"].i));
            std::string w;
            for (auto v : a.pairs) w += std::string(w.empty() ? "" : ",") + (v == SAME ? "\"same\"" : v == DIFFERENT ? "\"different\"" : "\"unknown\"");
            out = "{\"role\":" + put(a.role) + ",\"residual\":" + put(a.residual) + ",\"members\":" + put(a.members) + ",\"relations\":[" + w + "]}";
        } else throw std::runtime_error("unknown operation");
        std::cout << out << std::endl;
    }
}
