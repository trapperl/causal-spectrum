#include "model.h"
#include <array>
#include <cassert>
#include <iostream>
#include <random>

using namespace ctx;

using Counts = std::array<uint32_t, 256>;

// Test the whole distribution, including every zero, without rounding.
static void check(const std::vector<Mass>& q, const Counts& counts) {
    assert(q.size() == counts.size());
    Mass total;
    uint64_t n = 0;
    for (int i = 0; i < 256; ++i) {
        total.add(q[i]);
        n += counts[i];
    }
    assert(n && !total.zero());
    for (int i = 0; i < 256; ++i)
        assert(q[i] * Mass(n) == total * Mass(counts[i]));
}

static void swaps() {
    // Equal supports alone are insufficient. Proportional counts do agree.
    auto m = Model::fit({'a',0, 'a',1, 'b',0, 'b',0, 'b',1, 'b',1,
                        'c',0, 'c',0, 'c',0, 'c',1}, 2, 2, 0, 0);
    assert(m.states(1) == 2);
    assert(m.role({'a'}) == m.role({'b'}));
    assert(m.role({'a'}) != m.role({'c'}));
    assert(m.role({'d'}) == -1);
    check(m.predict({'c',-1}, 1), {3,1});

    // The immediate byte agrees but the same byte leads to different futures.
    auto delayed = Model::fit({0,7,0, 1,7,1}, 3, 3, 256, 0);
    assert(delayed.role({0}) != delayed.role({1}));
    check(delayed.predict({-1,-1,1}, 0), {0,1});
    check(delayed.predict({0,-1,-1}, 2), {1,0});
}

template<class E = std::invalid_argument, class F>
static void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    assert(false && "expected rejection");
}

// Filter complete records directly, without consulting the learned states.
static void oracle(const Model& m, const Bytes& data, const Mask& mask) {
    for (int t = 0; t < m.width(); ++t) if (mask[t] == -1) {
        Counts counts{};
        for (size_t p = 0; p < data.size(); p += mask.size()) {
            bool fits = true;
            for (int j = 0; j < m.width(); ++j)
                if (mask[j] >= 0 && mask[j] != data[p+j]) fits = false;
            if (fits) ++counts[data[p+t]];
        }
        if (std::accumulate(counts.begin(), counts.end(), 0))
            check(m.predict(mask,t), counts);
        else
            rejects<std::domain_error>([&] { m.predict(mask,t); });
    }
}

static void parity() {
    Bytes data;
    for (int k = 0; k < 16; ++k) {
        int y = 0;
        for (int j = 0; j < 4; ++j) {
            const int bit = (k >> j) & 1;
            data.push_back(bit);
            y ^= bit;
        }
        data.push_back(y);
    }
    auto m = Model::fit(data, 5, 5, 256, 0);
    for (int depth = 1; depth <= 4; ++depth) assert(m.states(depth) == 2);
    assert(m.role({0,0}) == m.role({1,1}));
    assert(m.role({0,0}) != m.role({0,1}));

    // Enumerate all supported partial observations and every possible query.
    for (int code = 0; code < 243; ++code) {
        Mask mask(5);
        int k = code;
        for (int& b : mask) { b = k % 3 - 1; k /= 3; }
        oracle(m, data, mask);
    }
}

static void tiny_records() {
    std::mt19937_64 rng(17);
    for (int w = 3; w <= 6; ++w) {
        Bytes data;
        for (int k = 0; k < 12; ++k) {
            Bytes row(w);
            for (auto& b : row) b = uint8_t(rng()%3);
            for (int j = 0; j <= k%3; ++j) data.insert(data.end(),row.begin(),row.end());
        }
        const auto table = Model::fit(data,w,w,0,0).pack();
        auto m = Model::unpack(table);
        assert(table == m.pack() && m.records() == 24);
        for (int t = 0; t < w; ++t) assert(!m.rounded(t));
        for (int visible = 0; visible < (1<<w); ++visible) {
            Mask mask(w,-1);
            for (int t = 0; t < w; ++t) if (visible & (1<<t))
                mask[t] = data[(rng()%24)*w+t];
            oracle(m,data,mask);
        }
        Mask unsupported(w,-1);
        unsupported[0] = 255;
        oracle(m,data,unsupported);
        rejects<std::domain_error>([&] { m.sample(unsupported,rng); });
    }
}

static void invalid_input() {
    rejects([] { Model::fit({1,2,3},2,2); });
    rejects([] { Model::fit({1},1,0); });
    auto m = Model::fit({1,2,3,4},2,2);
    rejects([&] { m.predict({1,2},1); });
    rejects([&] { m.predict({-1,-1},2); });
    rejects([&] { m.predict({256,-1},1); });
    rejects([&] { m.predict({-1},0); });
    auto v = m.pack();
    v.pop_back();
    rejects([&] { Model::unpack(v); });
    v = m.pack();
    v[0] = -1;
    rejects([&] { Model::unpack(v); });
    v = m.pack();
    v.back() = 0;
    rejects([&] { Model::unpack(v); });
}

static void walk() {
    // From A we reach B with probability 1/4 via their shared y.
    const Bytes data{'A','x', 'A','y', 'B','y', 'B','z'};
    for (int w : {0, 64, 256}) {
        auto m = Model::fit(data, 2, 2, w, 0);
        Counts forward{}, backward{};
        forward['x'] = 1024 - w;
        forward['y'] = 1024;
        forward['z'] = w;
        check(m.predict({'A',-1}, 1), forward);
        backward['A'] = 1024 - w;
        backward['B'] = w;
        check(m.predict({-1,'x'}, 0), backward);
    }
}

static void bytes_and_replay() {
    auto m = Model::fit({0,255,0}, 2, 1, 64, 1);
    auto copy = Model::unpack(m.pack());
    assert(m.pack() == copy.pack());
    const Mask unseen{42,-1};
    auto q = m.predict(unseen, 1);
    assert(q == copy.predict(unseen, 1));
    for (const auto& x : q) assert(!x.zero());
    assert(q[0] == q[255] && q[42] < q[0]);
    std::mt19937_64 a(23), b(23);
    for (int i = 0; i < 32; ++i) {
        auto x = m.sample(unseen, a);
        assert(x.size() == 2 && x[0] == 42);
        assert(x == copy.sample(unseen, b));
    }
    auto clean = Model::fit({0,255,0}, 2, 1, 0, 0);
    assert(clean.sample({-1,255}, a) == Bytes({0,255}));
    assert(clean.sample({-1,0}, a) == Bytes({255,0}));
}

int main() {
    swaps();
    parity();
    tiny_records();
    invalid_input();
    walk();
    bytes_and_replay();
    std::cout << "context checks passed\n";
}
