// One checkpoint: every observation kept by ID, every law, and every loan of
// one law's evidence to another. Withdrawing a loan never touches a count.
#pragma once
#include <fstream>
#include <memory>
#include <set>
#include "exact.h"
#include "link.h"

namespace v1 {
struct Event { i64 id; int law; std::vector<Sym> x; int y; };  // y<0: not seen
struct Loan { int to, from; std::vector<Sym> at; bool on; };

struct Memory {
    std::vector<Law> laws;
    std::vector<Loan> loans;
    std::vector<Link> links;     // what one kind of experience lends another
    std::vector<Event> events;   // individually addressable evidence
    std::set<i64> ids;
    std::map<std::string, i64> facts;  // versions, seeds, source counts
    std::map<std::string, std::vector<int32_t>> tables;  // learned patterns and kinds

    int add(Law l) { laws.push_back(std::move(l)); return int(laws.size()) - 1; }
    int find(const std::string& s) const {
        for (size_t i = 0; i < laws.size(); ++i) if (laws[i].name == s) return int(i);
        throw std::out_of_range("no law " + s);
    }
    Law& operator[](const std::string& s) { return laws[find(s)]; }
    const Law& operator[](const std::string& s) const { return laws[find(s)]; }

    bool observe(Event e) {
        if (e.law < 0 || e.law >= int(laws.size()) || e.y >= laws[e.law].K ||
            int(e.x.size()) != laws[e.law].F() || !ids.insert(e.id).second) return false;
        if (e.y >= 0) laws[e.law].learn(e.x.data(), e.y);
        events.push_back(std::move(e));
        return true;
    }
    // Exact forecast along the same path the fast forecast uses.
    Row exact(int law, const std::vector<Sym>& x) const {
        const Law& l = laws.at(law);
        Row r = flat(l.K);
        for (auto& b : loans) if (b.on && b.to == law) r = exact(b.from, b.at);
        for (int i = 0;; i = l.nodes[i].kid[passes(l.nodes[i].test, x.data())]) {
            r = blend(std::vector<i64>(&l.n[size_t(i) * l.K], &l.n[size_t(i) * l.K] + l.K), r);
            if (l.nodes[i].kid[0] < 0) return r;
        }
    }
    std::vector<i64> donors(int law) const {  // which observations a loan rests on
        std::vector<i64> out;
        for (auto& b : loans)
            if (b.on && b.to == law)
                for (auto& e : events)
                    if (e.law == b.from && e.y >= 0 &&
                        laws[b.from].leaf(e.x.data()) == laws[b.from].leaf(b.at.data()))
                        out.push_back(e.id);
        std::sort(out.begin(), out.end());
        return out;
    }
    void save(const std::string& path) const {
        std::ofstream f(path + ".part", std::ios::binary);
        Out o{f};
        o.str("V1 checkpoint 3");
        o.raw(int(laws.size()));
        for (auto& l : laws) v1::save(o, l);
        o.raw(int(loans.size()));
        for (auto& b : loans) { o.raw(b.to); o.raw(b.from); o.vec(b.at); o.raw(int(b.on)); }
        o.raw(int(events.size()));
        for (auto& e : events) { o.raw(e.id); o.raw(e.law); o.vec(e.x); o.raw(e.y); }
        o.raw(int(facts.size()));
        for (auto& [k, v] : facts) { o.str(k); o.raw(v); }
        o.raw(int(links.size()));
        for (auto& l : links) l.save(o);
        o.raw(int(tables.size()));
        for (auto& [k, v] : tables) { o.str(k); o.vec(v); }
        o.str("end");
        f.close();
        if (!f || std::rename((path + ".part").c_str(), path.c_str()))
            throw std::runtime_error("cannot save checkpoint");
    }
    static Memory load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open checkpoint");
        In i{f};
        Memory m;
        std::string s;
        int n;
        i.str(s);
        if (s != "V1 checkpoint 3") throw std::runtime_error("not a V1 checkpoint, or an older one: train again");
        i.raw(n); m.laws.resize(n);
        for (auto& l : m.laws) v1::load(i, l);
        i.raw(n); m.loans.resize(n);
        for (auto& b : m.loans) { int on; i.raw(b.to); i.raw(b.from); i.vec(b.at); i.raw(on); b.on = on; }
        i.raw(n); m.events.resize(n);
        for (auto& e : m.events) { i.raw(e.id); i.raw(e.law); i.vec(e.x); i.raw(e.y); m.ids.insert(e.id); }
        i.raw(n);
        while (n--) { i64 v; i.str(s); i.raw(v); m.facts[s] = v; }
        i.raw(n); m.links.resize(n);
        for (auto& l : m.links) { l.load(i); l.check(m[l.law]); }
        i.raw(n);
        while (n--) { i.str(s); i.vec(m.tables[s]); }
        i.str(s);
        if (s != "end") throw std::runtime_error("checkpoint cut short");
        return m;
    }
};
}  // namespace v1
