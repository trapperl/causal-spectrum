#pragma once
#include "model.h"
#include "../v1/memory.h"
#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>

namespace ctx {
inline constexpr const char* key = "context byte model 1";

inline int number(const std::string& s) {
    int x;
    auto r = std::from_chars(s.data(), s.data()+s.size(), x);
    if (r.ec != std::errc() || r.ptr != s.data()+s.size() || x < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return x;
}
inline Mask parse(const std::string& s) {
    if (s.size()%2) throw std::invalid_argument("expected pairs of hex digits or ??");
    Mask m;
    for (size_t i = 0; i < s.size(); i += 2) {
        if (s.compare(i,2,"??") == 0) { m.push_back(-1); continue; }
        unsigned b;
        auto r = std::from_chars(s.data()+i,s.data()+i+2,b,16);
        if (r.ec != std::errc() || r.ptr != s.data()+i+2)
            throw std::invalid_argument("invalid hex byte");
        m.push_back(int(b));
    }
    return m;
}
inline std::string hex(const Bytes& bytes) {
    const char* digits = "0123456789abcdef";
    std::string s;
    for (auto b : bytes) {
        s += digits[b/16];
        s += digits[b%16];
    }
    return s;
}
inline void info(const Model& m) {
    std::cout << m.records() << " windows, width " << m.width()
              << ", walk " << m.sharing() << "/256, noise " << m.errorRate() << "/256\n"
              << "depth prefixes roles rounded\n";
    for (int t = 0; t < m.width(); ++t)
        std::cout << t << ' ' << m.prefixes(t) << ' ' << m.states(t) << ' '
                  << (m.rounded(t) ? "yes" : "no") << '\n';
}
inline void display(const Weights& w) {
    Mass total;
    std::vector<int> order;
    for (int b = 0; b < 256; ++b) if (!w[b].zero()) {
        total.add(w[b]); order.push_back(b);
    }
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return w[b] < w[a];});
    std::cout << "total " << total.decimal() << '\n';
    for (int b : order) std::cout << hex({uint8_t(b)}) << ' ' << w[b].decimal() << '\n';
}
inline int command(int argc, char** argv) {
    const char* usage =
        "v1 context train OUT DATA WIDTH STRIDE [WALK [NOISE [BASE]]]\n"
        "v1 context info FILE\n"
        "v1 context predict FILE HEX_MASK INDEX\n"
        "v1 context sample FILE HEX_MASK SEED\n"
        "v1 context next FILE HEX_PREFIX\n"
        "v1 context generate FILE HEX_PREFIX COUNT SEED";
    if (argc < 3) throw std::invalid_argument(usage);
    std::string op = argv[1], file = argv[2];
    if (op == "train") {
        if (argc < 6 || argc > 9) throw std::invalid_argument(usage);
        if (file == argv[3] || (argc == 9 && file == argv[8]))
            throw std::invalid_argument("use a separate output file");
        std::ifstream in(argv[3],std::ios::binary);
        if (!in) throw std::runtime_error("cannot open data");
        Bytes data{std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
        if (in.bad()) throw std::runtime_error("cannot read data");
        auto model = Model::fit(data,number(argv[4]),number(argv[5]),
                                argc > 6 ? number(argv[6]) : 64,
                                argc > 7 ? number(argv[7]) : 1);
        v1::Memory mem;
        if (argc == 9) mem = v1::Memory::load(argv[8]);
        mem.tables[key] = model.pack();
        mem.save(file);
        info(model);
        return 0;
    }
    auto mem = v1::Memory::load(file);
    if (!mem.tables.count(key)) throw std::invalid_argument("checkpoint has no context model");
    auto model = Model::unpack(mem.tables.at(key));
    if (op == "info" && argc == 3) info(model);
    else if (op == "predict" && argc == 5) display(model.predict(parse(argv[3]),number(argv[4])));
    else if (op == "sample" && argc == 5) {
        std::mt19937_64 rng(number(argv[4]));
        std::cout << hex(model.sample(parse(argv[3]),rng)) << '\n';
    } else if ((op == "next" && argc == 4) || (op == "generate" && argc == 6)) {
        auto m = parse(argv[3]);
        if (std::find(m.begin(),m.end(),-1) != m.end()) throw std::invalid_argument("prefix has holes");
        Bytes history(m.begin(),m.end());
        if (op == "next") display(model.next(history));
        else {
            int count = number(argv[4]);
            std::mt19937_64 rng(number(argv[5]));
            for (int j = 0; j < count; ++j) history.push_back(model.generate(history,rng));
            std::cout << hex(history) << '\n';
        }
    } else throw std::invalid_argument(usage);
    return 0;
}
}  // namespace ctx
