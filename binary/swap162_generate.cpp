// 162. Referee only. None of the wiring, role codes, seeds or control
// decisions travel on the learner's input stream.
#include "swap162.h"
#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>

namespace s162 {
namespace {
using RNG = std::mt19937_64;
using Pins = std::array<uint64_t,8>;
using Perm = std::array<int,8>;
using List = std::array<int,16>;

// Specify sampling down to the word stream, independent of std::shuffle
// or distribution implementations. Discard the short end before modulo.
int draw(RNG& rng, uint64_t n) {
    const uint64_t reject = (uint64_t{0} - n) % n;
    uint64_t r;
    do r = rng(); while (r < reject);
    return static_cast<int>(r % n);
}
template<class T> void permute(T& x, RNG& rng) {
    for (size_t i = x.size(); i > 1; --i)
        std::swap(x[i-1], x[draw(rng,i)]);
}
Perm names(RNG& rng) {
    Perm a{0,1,2,3,4,5,6,7};
    permute(a,rng);
    return a;
}
struct Code { List role, spelling; };
bool red_ok(const List& p) {
    List mate{};
    for (int i = 0; i < 16; ++i) mate[p[i]] = p[i^1];
    for (int x = 0; x < 16; ++x) {
        const int dist = __builtin_popcount(x ^ mate[x]);
        if (dist < 2 || dist > 3) return false;
        for (int bit : {1,2,4,8})
            if (mate[x^bit] == (mate[x]^bit)) return false;
    }
    return true;
}
Code codebook(bool red, RNG& rng) {
    List p{};
    if (red) {
        std::iota(p.begin(),p.end(),0);
        for (int n = 0; ; ++n) {
            if (n == 65536) throw std::runtime_error("red matching cap");
            permute(p,rng);
            if (red_ok(p)) break;
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            p[2*i] = i;
            p[2*i+1] = i ^ 15;
        }
    }
    const Perm labels = names(rng);
    Code c{};
    for (int i = 0; i < 8; ++i) {
        const int flip = draw(rng,2);
        for (int k : {0,1}) {
            c.role[p[2*i+k]] = labels[i];
            c.spelling[p[2*i+k]] = k ^ flip;
        }
    }
    return c;
}
// Spread a block spelling over its positions in a sorted edge scope.
List expand(const Mask& block, const Mask& scope) {
    List result{};
    for (int i = 0; i < 4; ++i) {
        const int j = int(std::find(scope.begin(),scope.end(),block[i]) - scope.begin());
        if (j == 8) throw std::runtime_error("incomplete edge");
        for (int x = 0; x < 16; ++x) result[x] |= ((x >> i) & 1) << j;
    }
    return result;
}
int index_of(const Pins& pins, const Mask& scope, int mode) {
    int cell = mode << 8;
    for (int i = 0; i < 8; ++i) {
        int bit = scope[i];
        cell |= int((pins[bit/64] >> (bit%64)) & 1) << i;
    }
    return cell;
}
} // namespace

void generate(Tape& tape, Truth& truth, int d, int view, std::array<uint64_t,5> seeds) {
    if ((d != 128 && d != 512) || view < 0 || view >= 4)
        throw std::runtime_error("bad generator dimensions");
    RNG wiring(seeds[0]), roles(seeds[1]), tables(seeds[2]),
        records(seeds[3]), changes(seeds[4]);
    truth = Truth{};
    truth.view = view;
    tape = Tape{d,3*d/16,{}};
    Mask pins(d);
    std::iota(pins.begin(),pins.end(),0);
    permute(pins,wiring);
    std::vector<Code> codes;
    const int half = d/8;
    struct Edge { int red, blue; };
    std::vector<Edge> edges;
    for (int i = 0; i < 2*half; ++i) {
        Mask block(pins.begin()+4*i,pins.begin()+4*i+4);
        std::sort(block.begin(),block.end());
        truth.blocks.push_back(block);
        codes.push_back(codebook(i%2 == 0,roles));
        // Even-to-next edges form the perfect matching in both regions.
        if (i%2 == 0) edges.push_back({i,i+1});
        else if (i >= half) edges.push_back({i+1 == 2*half ? half : i+1,i});
    }
    permute(edges,wiring);
    truth.tables.resize(tape.m);
    const int censored = draw(changes,half/2);
    for (int j = 0; j < tape.m; ++j) {
        const auto [r,b] = edges[j];
        const Mask& red = truth.blocks[r];
        const Mask& blue = truth.blocks[b];
        Mask scope = red;
        scope.insert(scope.end(),blue.begin(),blue.end());
        std::sort(scope.begin(),scope.end());
        truth.scopes.push_back(scope);
        const List u = expand(red,scope), v = expand(blue,scope);
        const Perm P[4] = {{0,1,2,3,4,5,6,7}, {0,7,6,5,4,3,2,1},
                           {0,1,2,3,5,6,7,4}, names(tables)};
        Table& out = truth.tables[j];
        for (int t = 0; t < 4; ++t) {
            const Perm label = names(tables);
            for (int x = 0; x < 16; ++x)
                for (int y = 0; y < 16; ++y) {
                    int s = codes[r].role[x] + P[t][codes[b].role[y]];
                    if (view == 2 && t == 3)
                        s += 2*codes[r].spelling[x] + codes[b].spelling[y];
                    out[(t<<8) | u[x] | v[y]] = uint8_t(label[s%8]);
                }
        }
        if (r+1 == b) {
            const int cell = 768 + draw(changes,256);
            const int alt = (out[cell] + 1 + draw(changes,7)) % 8;
            if (view == 1) out[cell] = uint8_t(alt);
            // D hides exactly the B perturbation at one isolated edge.
            if (view == 3 && r == 2*censored) {
                truth.missing_lamp = j;
                truth.missing_index = cell;
                truth.alternate = alt;
            }
        }
    }
    tape.rows.reserve(24576);
    for (int k = 0; k < 26624 && tape.rows.size() < 24576; ++k) {
        ++truth.proposals;
        Record row{};
        row.mode = draw(records,4);
        for (int w = 0; w < d/64; ++w) row.pins[0][w] = records();
        row.pins[1] = row.pins[0];
        for (int n = 0; n < 4; ) {
            const int i = draw(records,d);
            const uint64_t bit = uint64_t{1} << (i%64);
            if ((row.pins[1][i/64] ^ row.pins[0][i/64]) & bit) continue;
            row.pins[1][i/64] ^= bit;
            ++n;
        }
        bool censored_row = false;
        for (int side : {0,1})
            for (int j = 0; j < tape.m; ++j) {
                const int cell = index_of(row.pins[side],truth.scopes[j],row.mode);
                if (j == truth.missing_lamp && cell == truth.missing_index)
                    censored_row = true;
                row.lamps[side][j] = truth.tables[j][cell];
            }
        if (!censored_row) tape.rows.push_back(row);
    }
    if (tape.rows.size() != 24576) throw std::runtime_error("proposal cap");
}

namespace {
using Count = long long;
using Bins = std::array<int,32>; // first frames by (mode, symbol)
Mask top8(const std::vector<Count>& score) {
    Mask order(score.size());
    std::iota(order.begin(),order.end(),0);
    std::partial_sort(order.begin(),order.begin()+8,order.end(),[&](int i,int j){
        return score[i] != score[j] ? score[i] > score[j] : i < j;
    });
    order.resize(8);
    std::sort(order.begin(),order.end());
    return order;
}
Count deviation(const Bins& n, const Bins& v) {
    Count total = 0;
    for (int t = 0; t < 32; t += 8) {
        Count nt = 0, vt = 0;
        for (int k = t; k < t+8; ++k) {
            nt += n[k];
            vt += v[k];
        }
        for (int k = t; k < t+8; ++k)
            total += std::abs(nt*v[k] - vt*n[k]);
    }
    return total;
}
void static_screen(const Tape& tape, int j, const Mask& answer, Metrics& m) {
    // Order bits within each pin by (mode, symbol), padding each bin with
    // zeroes to a word boundary. Each AND counts only the 11 joint setting.
    // The other three settings follow by subtraction from the marginals.
    Bins n{}, start{}, pos{};
    for (auto& r : tape.rows) ++n[8*r.mode+r.lamps[0][j]];
    int words = 0;
    for (int k = 0; k < 32; ++k) {
        start[k] = words;
        words += (n[k]+63)/64;
    }
    std::vector<std::vector<uint64_t>> bits(tape.d,std::vector<uint64_t>(words));
    std::vector<Bins> ones(tape.d);
    for (auto& r : tape.rows) {
        const int k = 8*r.mode+r.lamps[0][j], at = pos[k]++;
        for (int i = 0; i < tape.d; ++i)
            if ((r.pins[0][i/64] >> (i%64)) & 1) {
                bits[i][start[k]+at/64] |= uint64_t{1} << (at%64);
                ++ones[i][k];
            }
    }
    std::vector<Count> single(tape.d), best(tape.d);
    for (int a = 0; a < tape.d; ++a) {
        single[a] = 2 * deviation(n,ones[a]); // complementary deviations agree
        for (int b = 0; b < a; ++b) {
            Bins both{}, left{}, right{}, neither{};
            for (int k = 0; k < 32; ++k) {
                int sum = 0;
                for (int w = start[k]; w < start[k]+(n[k]+63)/64; ++w)
                    sum += __builtin_popcountll(bits[a][w] & bits[b][w]);
                both[k] = sum;
                left[k] = ones[a][k] - sum;
                right[k] = ones[b][k] - sum;
                neither[k] = n[k] - sum - left[k] - right[k];
            }
            const Count s = deviation(n,both) + deviation(n,left)
                          + deviation(n,right) + deviation(n,neither);
            best[a] = std::max(best[a],s);
            best[b] = std::max(best[b],s);
        }
    }
    m["static_single_exact2"] += top8(single) == answer;
    m["static_pair_exact2"] += top8(best) == answer;
    m["static_pairs_screened"] += tape.d*(tape.d-1)/2;
}
} // namespace

Metrics controls(const Tape& tape, const Truth& truth, uint64_t seed) {
    Metrics m;
    for (int j : {0,1}) static_screen(tape,j,truth.scopes[j],m);

    // Oracle controls. Use the supplied scopes to project observations.
    // Do not fill holes from truth when scoring the permissive rules.
    std::vector<Mask> incident(tape.d);
    std::vector<Table> seen(tape.m);
    for (int j = 0; j < tape.m; ++j) {
        const Mask& scope = truth.scopes[j];
        for (int i : scope) incident[i].push_back(j);
        seen[j].fill(255);
        for (auto& row : tape.rows)
            for (int side : {0,1})
                seen[j][index_of(row.pins[side],scope,row.mode)] = row.lamps[side][j];
    }
    std::map<Mask,Mask> incidence;
    for (int i = 0; i < tape.d; ++i) incidence[incident[i]].push_back(i);
    RNG rng(seed);
    for (auto key : {"shuffled_unsafe","shuffled_missed","one_exception_unsafe",
                     "one_exception_missing","missing_unsafe_base","missing_unsafe_alt",
                     "incidence_isolated_merged","incidence_cycle_exact"})
        m[key] = 0;
    for (auto& block : truth.blocks) {
        const Mask& lamps = incident[block.front()];
        const Mask& guess = incidence.at(lamps);
        if (lamps.size() == 1 && guess == truth.scopes[lamps[0]]) {
            if (block.front() == guess.front()) ++m["incidence_isolated_merged"];
        } else if (lamps.size() == 2 && guess == block) {
            ++m["incidence_cycle_exact"];
        } else throw std::runtime_error("incidence fixture");

        // The shuffled control receives the actual class partition, including
        // B's split pairs. Compute that partition directly from table equality.
        int diff[16][16]{}, alt[16][16]{}, observed[16][16]{}, holes[16][16]{};
        for (int j : lamps) {
            const List loc = expand(block,truth.scopes[j]);
            for (int ctx = 0; ctx < 1024; ++ctx) {
                if (ctx & loc[15]) continue;
                auto alternate = [&](int cell) {
                    return j == truth.missing_lamp && cell == truth.missing_index
                           ? truth.alternate : int(truth.tables[j][cell]);
                };
                for (int a = 0; a < 16; ++a)
                    for (int b = 0; b < a; ++b) {
                        const int u = ctx | loc[a], v = ctx | loc[b];
                        diff[a][b] += truth.tables[j][u] != truth.tables[j][v];
                        alt[a][b] += alternate(u) != alternate(v);
                        if (seen[j][u] == 255 || seen[j][v] == 255)
                            ++holes[a][b];
                        else observed[a][b] += seen[j][u] != seen[j][v];
                    }
            }
        }
        List p{};
        std::iota(p.begin(),p.end(),0);
        if (truth.view < 2) permute(p,rng);
        for (int a = 0; a < 16; ++a)
            for (int b = 0; b < a; ++b) {
                const bool safe = diff[a][b] == 0;
                if (truth.view < 2) {
                    const bool merge = !diff[std::max(p[a],p[b])][std::min(p[a],p[b])];
                    m["shuffled_unsafe"] += merge && !safe;
                    m["shuffled_missed"] += !merge && safe;
                }
                if (holes[a][b]) ++m["one_exception_missing"];
                else m["one_exception_unsafe"] += observed[a][b] <= 1 && !safe;
                if (truth.view == 3 && !observed[a][b]) {
                    m["missing_unsafe_base"] += !safe;
                    m["missing_unsafe_alt"] += alt[a][b] != 0;
                }
            }
    }
    if (m["incidence_isolated_merged"] != tape.d/16 ||
        m["incidence_cycle_exact"] != tape.d/8 ||
        (truth.view == 1 && !m["one_exception_missing"] &&
         m["one_exception_unsafe"] != tape.d/4) ||
        (truth.view == 3 && m["missing_unsafe_alt"] < 2))
        throw std::runtime_error("oracle control fixture");
    return m;
}
} // namespace s162
