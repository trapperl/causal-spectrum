// round2 OUT SECONDS SEEDS GENERATIONS GAMES TREES EXAMS : see PROTOCOL2.md.
#define ROUND2
// Finished arms are skipped on restart. Every line of log.jsonl is integers.
#include "arena.h"
#include <fstream>
#include <map>
const char *ARM[] = {"tree-look2", "one-step", "one-step-look2", "closure2", "small-look2"};
const int ORDER[] = {3, 2, 4, 0, 1}; // closure2 first: it sets the state budget for "small-look2"
std::string marks(const Forest &f, const std::vector<Exam> &ex) {
    std::string s(ex.size(), '0');
    #pragma omp parallel for
    for (size_t i = 0; i < ex.size(); i++) { int c = pick(f, ex[i].g), hi = -2; for (int k = 0; k < 7; k++) hi = std::max(hi, int(ex[i].v[k])); s[i] = ex[i].v[c] == hi ? '1' : '0'; }
    return s;
}
void match(const Forest &a, const Forest &b, int pairs, u64 seed, int out[3]) { // wins, draws, losses for a
    int w = 0, d = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:w, d)
    for (int i = 0; i < pairs * 2; i++) {
        Connect4 g; u64 r = mix(seed << 32 ^ u64(i / 2)); int win = -1; bool bad = true;
        while (bad) { g = Connect4(); bad = false; while (g.ply < 6 && !bad) { r = mix(r); int c = int(r % 7); if (g.can(c)) bad = g.play(c); } }
        while (g.ply < 42) { bool first = (g.ply & 1) == (i & 1); if (g.play(pick(first ? a : b, g))) { win = first; break; } }
        w += win == 1; d += win < 0;
    }
    out[0] = w; out[1] = d; out[2] = pairs * 2 - w - d;
}
void save(const std::string &p, const Forest &f) {
    std::ofstream o(p + ".part", std::ios::binary); u64 k = f.size(); o.write((char *)&k, 8);
    for (auto &m : f) { u64 n = m.node.size(); o.write((char *)&n, 8); o.write((const char *)m.node.data(), n * sizeof(Node)); }
    o.close(); if (!o) throw std::runtime_error("save failed"); rename((p + ".part").c_str(), p.c_str());
}
bool load(const std::string &p, Forest &f) {
    std::ifstream i(p, std::ios::binary); if (!i) return false; u64 k; i.read((char *)&k, 8); f.resize(k);
    for (auto &m : f) { u64 n; i.read((char *)&n, 8); m.node.resize(n); i.read((char *)m.node.data(), n * sizeof(Node)); }
    return bool(i);
}
int main(int argc, char **argv) {
    if (argc < 8) return 2;
    std::string out = argv[1]; const int limit = atoi(argv[2]), seeds = atoi(argv[3]), gens = atoi(argv[4]); const u64 n = strtoull(argv[5], 0, 10); const int trees = atoi(argv[6]), nex = atoi(argv[7]);
    setenv("OPENING", "36", 1); const auto start = Clock::now(); std::ofstream log(out + "/log.jsonl", std::ios::app);
    const auto ex = exams(nex, env("EXAM", 77)); const Data held = games(20000, env("EXAM", 77) + 5, nullptr, 0);
    for (int seed = 1; seed <= seeds; seed++) {
        std::map<int, Forest> last; std::vector<u64> budget;
        for (int a : ORDER) {
            const std::string file = out + "/s" + std::to_string(seed) + "-" + ARM[a] + ".bin", plan = out + "/s" + std::to_string(seed) + "-budget.txt";
            if (load(file, last[a])) { if (a == 3) { std::ifstream b(plan); u64 v; while (b >> v) budget.push_back(v); } continue; }
            Config c; c.merge = a == 0 || a == 4 ? TREE : FULL; c.order = a == 3 ? 2 : 1; c.look = a == 1 ? 1 : 2; Data d; Forest f; u64 ratio_num = 64;
            for (int g = 0; g < gens; g++) {
                if (ms(start) / 1000 > limit) { puts("time limit"); return 3; }
                auto t0 = Clock::now(); Data more = games(n, u64(seed) * 100000 + a * 1000 + g, g ? &f : nullptr, 10);
                if (!g) { d.x.reserve(more.x.size() * gens * 11 / 10); d.y.reserve(more.x.size() * gens * 11 / 10); }
                d.x.insert(d.x.end(), more.x.begin(), more.x.end()); d.y.insert(d.y.end(), more.y.begin(), more.y.end()); Data().x.swap(more.x); int tg = ms(t0);
                Forest next; u64 states = 0; int tl = 0;
                for (int attempt = 0; attempt < (a == 4 ? 4 : 1); attempt++) { // "small" adjusts its minimum evidence to match full's states
                    if (a == 4) c.least = u32(std::max<u64>(64, ratio_num)), c.gain = 8;
                    next.clear(); states = 0; t0 = Clock::now();
                    for (int t = 0; t < trees; t++) { c.seed = u64(seed) * 1000000 + g * 1000 + t; next.push_back(learn(d, c)); states += next.back().node.size(); }
                    tl += ms(t0);
                    if (a != 4) break;
                    u64 want = budget.at(g); if (states * 20 <= want * 21 && states * 20 >= want * 19) break;
                    ratio_num = std::max<u64>(64, c.least * states / want);
                }
                f.swap(next); if (a == 3) budget.push_back(states);
                u64 err = 0;
                #pragma omp parallel for reduction(+:err)
                for (size_t i = 0; i < held.x.size(); i++) { i64 e = guess(f, held.x[i]) - (held.y[i] == 2 ? 65535 : held.y[i] == 1 ? 32768 : 0); err += u64(e * e) >> 16; }
                std::string m = marks(f, ex); u64 ok = std::count(m.begin(), m.end(), '1');
                log << "{\"seed\":" << seed << ",\"arm\":\"" << ARM[a] << "\",\"gen\":" << g << ",\"boards\":" << d.x.size() << ",\"states\":" << states << ",\"least\":" << c.least << ",\"best\":" << ok << ",\"of\":" << ex.size() << ",\"error\":" << err / held.x.size() << ",\"play_ms\":" << tg << ",\"learn_ms\":" << tl;
                if (g == gens - 1 || g == gens / 2) log << ",\"marks\":\"" << m << "\"";
                log << "}" << std::endl;
            }
            if (a == 3) { std::ofstream b(plan); for (u64 v : budget) b << v << '\n'; }
            save(file, f); last[a].swap(f);
        }
        for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) { int r[3]; match(last[i], last[j], 5000, 880000 + seed, r); log << "{\"seed\":" << seed << ",\"match\":[\"" << ARM[i] << "\",\"" << ARM[j] << "\"],\"wdl\":[" << r[0] << ',' << r[1] << ',' << r[2] << "]}" << std::endl; }
    }
    puts("complete");
}
