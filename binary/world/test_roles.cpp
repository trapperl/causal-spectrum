#include "roles.h"
#include <cassert>
#include <iostream>
#include <random>
#include <sstream>

using world::Roles;
constexpr uint32_t U = 1u << 24;

static void snapshots() {
    Roles r;
    r.rebuild();
    assert(!r.parts() && !r.version() && !r.exactCount() && !r.coarseCount());
    bool bad = false;
    try { r.add(0,0,0); } catch (const std::invalid_argument&) { bad = true; }
    assert(bad);
    r.add(1,1,2);
    r.add(2,1,2);
    r.add(2,1,2);
    r.add(3,1,3);
    assert(!r.support(2) && !r.coarse(2) && !r.exact(2) && r.pairs() == 3);
    for (auto p : r.walk(2)) assert(!p);
    r.rebuild();
    assert(r.parts() == 3 && r.exactCount() == 2 && r.support(2) == 2);
    uint32_t same = r.exact(1), other = r.exact(3);
    assert(same && same == r.exact(2) && same != other);
    auto v = r.version();
    r.add(2,1,2);
    r.rebuild();
    assert(r.exact(2) == same && r.version() == v);
    r.add(1,0,255);
    assert(r.walk(1)[0] == 0 && r.support(1) == 1);
    r.rebuild();
    assert(r.version() > v && r.exact(3) == other);
    assert(r.exact(1) != same && r.exact(2) != same && r.exact(1) != r.exact(2));
    assert(!r.exact(99999) && !r.coarse(99999) && !r.support(99999));
}

static void questions() {
    // Marginals are identical. Two classes differ in the relationship
    // between the two bytes, with an occasional contradictory example.
    Roles r;
    for (uint32_t i = 1; i <= 4; ++i) {
        for (int j = 0; j < 20; ++j) {
            bool flip = (i > 2) != (j < int(i%2));
            r.add(i,0,flip);
            r.add(i,1,!flip);
        }
    }
    r.rebuild();
    assert(r.exactCount() == 4 && r.coarseCount() == 2);
    assert(r.coarse(1) == r.coarse(2) && r.coarse(2) != r.coarse(3));
    assert(r.coarse(3) == r.coarse(4));
    assert(r.questions().size() == 1);
    const auto& q = r.questions()[0];
    assert(q.outcomes.size() == 2 && q.above == 80 && q.below == 80);
    assert(q.aboveHits == 78 && q.belowHits == 2);
}

static void walk() {
    Roles r;
    r.add(1,'x',0);
    r.add(1,'y',0);
    r.add(2,'y',0);
    r.add(2,'z',0);
    r.add(3,'y',1); // same next byte, different successor
    r.add(3,'w',1);
    r.rebuild();
    auto x = r.walk(1);
    assert(x['x'] == 3*U/8 && x['y'] == U/2 && x['z'] == U/8 && x['w'] == 0);
    assert(r.walk(2)['x'] == U/8 && r.walk(3)['w'] == U/2);
}

static void deterministic() {
    Roles a,b;
    std::mt19937 rng(13);
    std::vector<std::array<uint32_t,3>> data;
    for (int k = 0; k < 4096; ++k)
        data.push_back({uint32_t(1+rng()%73),uint32_t(rng()%256),uint32_t(rng()%7)});
    for (auto x : data) a.add(x[0],x[1],x[2]);
    std::reverse(data.begin(),data.end());
    for (auto x : data) b.add(x[0],x[1],x[2]);
    a.rebuild();
    b.rebuild();
    for (uint32_t i = 1; i <= 73; ++i) {
        auto w = a.walk(i);
        assert(std::accumulate(w.begin(),w.end(),uint64_t(0)) == U);
        assert(w == b.walk(i) && a.coarse(i) == b.coarse(i) && a.exact(i) == b.exact(i));
    }
}

static std::string snapshot(const Roles& r) {
    std::ostringstream out;
    r.save(out);
    return out.str();
}

static Roles restore(const std::string& bytes) {
    std::istringstream in(bytes);
    auto r = Roles::load(in);
    assert(in.peek() == std::char_traits<char>::eof());
    return r;
}

static void restart() {
    Roles a;
    assert(snapshot(restore(snapshot(a))) == snapshot(a));
    for (int j = 0; j < 96; ++j) a.add(1+j%4,j%2,uint8_t(j%7));
    assert(snapshot(restore(snapshot(a))) == snapshot(a));
    a.rebuild();
    a.add(1,0,0);
    a.add(2,255,42);
    a.add(5,255,255);
    auto bytes = snapshot(a);
    auto b = restore(bytes);
    assert(snapshot(b) == bytes);
    assert(b.parts() == 4 && !b.support(5) && b.pairs() == a.pairs());
    assert(!b.questions().empty() && b.questions().size() == a.questions().size());
    for (uint32_t i = 1; i <= 5; ++i) {
        assert(b.walk(i) == a.walk(i));
        assert(b.exact(i) == a.exact(i) && b.coarse(i) == a.coarse(i));
        a.add(i,1,7);
        b.add(i,1,7);
    }
    a.rebuild();
    b.rebuild();
    assert(snapshot(a) == snapshot(b) && b.support(5) == 2);
    auto broken = bytes;
    broken[0] = broken[1] = broken[2] = broken[3] = 0;
    for (auto& bad : {bytes.substr(0,bytes.size()-1),broken}) {
        bool rejected = false;
        try { restore(bad); } catch (const std::runtime_error&) { rejected = true; }
        assert(rejected);
    }
}

int main() {
    snapshots();
    questions();
    walk();
    deterministic();
    restart();
    std::cout << "role checks passed\n";
}
