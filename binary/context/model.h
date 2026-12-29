#pragma once
#include "mass.h"
#include <array>
#include <map>
#include <numeric>
#include <utility>

namespace ctx {
using Bytes = std::vector<uint8_t>;
using Mask = std::vector<int>;  // -1 is hidden. All 256 bytes are data.
using Weights = std::vector<Mass>;

// At a given depth the columns of M are (next byte, successor role).
// An arc stores one nonzero M[i,c] and its two normalizations.
class Model {
    static constexpr int limit = 1 << 30;
    struct Event { int byte, child; };
    struct Arc { int i, c, n; uint32_t p = 0, b = 0; };
    struct Layer {
        int rows = 0, prefixes = 0, scale = 1;
        bool rounded = false;
        std::vector<Event> cols;
        std::vector<Arc> arcs;

        // Use a common denominator when possible. Only the transition
        // probabilities may be rounded. State discovery always uses counts.
        void compile() {
            std::vector<int> sums(rows + cols.size()), divisors(sums.size());
            for (const auto& a : arcs)
                for (int j : {a.i, rows+a.c}) {
                    sums[j] += a.n;
                    divisors[j] = std::gcd(divisors[j], a.n);
                }
            for (size_t j = 0; j < sums.size(); ++j) {
                if (!sums[j]) throw std::invalid_argument("empty context");
                int d = sums[j] / divisors[j];
                int64_t next = int64_t(scale / std::gcd(scale,d)) * d;
                if (next > limit) { scale = limit; rounded = true; break; }
                scale = int(next);
            }
            std::vector<int> left(sums.size(), scale), order(arcs.size());
            std::iota(order.begin(), order.end(), 0);
            for (bool rev : {false, true}) {
                auto index = [&](int k) { return rev ? rows+arcs[k].c : arcs[k].i; };
                auto rem = [&](int k) { return int64_t(arcs[k].n)*scale % sums[index(k)]; };
                for (int k : order) {
                    auto& a = arcs[k];
                    int j = index(k);
                    uint32_t q = uint32_t(int64_t(a.n)*scale / sums[j]);
                    (rev ? a.b : a.p) = q;
                    left[j] -= int(q);
                }
                if (!rounded) continue;
                std::sort(order.begin(), order.end(), [&](int x, int y) {
                    auto a = rem(x), b = rem(y);
                    return a == b ? x < y : a > b;
                });
                for (int k : order) if (left[index(k)] > 0) {
                    auto& a = arcs[k];
                    ++(rev ? a.b : a.p);
                    --left[index(k)];
                }
            }
        }

        // Apply P or B, or the transpose of either, without forming W.
        Weights pass(const Weights& x, bool fromRow, bool useP) const {
            Weights y(fromRow ? cols.size() : size_t(rows));
            for (const auto& a : arcs) {
                int src = fromRow ? a.i : a.c;
                if (!x[src].zero()) y[fromRow ? a.c : a.i].add(x[src], useP ? a.p : a.b);
            }
            return y;
        }
        // Forward uses xP and xPBP. Backward uses exactly their transposes.
        Weights step(const Weights& x, bool forward, int walk) const {
            auto direct = pass(x, forward, true);
            if (!walk) return direct;
            auto shared = pass(pass(direct, !forward, false), forward, true);
            if (walk == 256) return shared;
            for (size_t j = 0; j < shared.size(); ++j) {
                Mass a, b, y;
                a.add(direct[j], scale);
                b.add(a, scale);
                y.add(b, 256-walk);
                y.add(shared[j], walk);
                shared[j] = std::move(y);
            }
            return shared;
        }
    };
    std::vector<Layer> layers;
    int walk, noise, windows;
    Model(int w, int e, int n) : walk(w), noise(e), windows(n) {
        if (w < 0 || w > 256 || e < 0 || e > 256 || n < 1 || n > limit)
            throw std::invalid_argument("invalid walk, noise or sample count");
    }

    // Each edge in the sorted trie is also the ID of its child prefix.
    struct Raw { int parent, byte, n; };
    static Layer quotient(const std::vector<Raw>& edges, std::vector<int>& next) {
        Layer l;
        using Signature = std::vector<std::array<int,3>>;
        std::map<Signature,int> roles;
        std::map<std::pair<int,int>,int> columns;
        std::vector<int> begin, current;
        Signature sig;
        for (size_t i = 0, end; i < edges.size(); i = end) {
            int g = 0;
            for (end = i; end < edges.size() && edges[end].parent == edges[i].parent; ++end)
                g = std::gcd(g, edges[end].n);
            sig.clear();
            for (size_t k = i; k < end; ++k)
                sig.push_back({edges[k].byte, next.empty() ? 0 : next[k], edges[k].n/g});
            auto [it, fresh] = roles.emplace(sig, int(roles.size()));
            int id = it->second;
            current.push_back(id);
            if (fresh) {
                begin.push_back(int(l.arcs.size()));
                for (auto [b, child, count] : sig) {
                    auto [col, added] = columns.emplace(std::make_pair(b,child), int(l.cols.size()));
                    if (added) l.cols.push_back({b,child});
                    l.arcs.push_back({id,col->second,count*g});
                }
            } else {
                for (size_t k = i; k < end; ++k)
                    l.arcs[begin[id]+k-i].n += edges[k].n;
            }
        }
        l.prefixes = int(current.size());
        l.rows = int(roles.size());
        next.swap(current);
        l.compile();
        return l;
    }
    void check(const Mask& m) const {
        if (m.size() != layers.size()) throw std::invalid_argument("wrong mask length");
        for (int b : m) if (b < -1 || b > 255) throw std::invalid_argument("invalid byte");
    }
    // A uniform emission channel makes every byte possible with noise > 0.
    // A hidden position sums over every byte and contributes a common factor.
    uint32_t match(int observed, int byte) const {
        if (observed < 0) return 1;
        return noise + (observed == byte ? (256-noise)*256 : 0);
    }
    Weights advance(int t, const Weights& x, int observed) const {
        const auto& l = layers[t];
        auto w = l.step(x,true,walk);
        Weights y(states(t+1));
        for (size_t c = 0; c < w.size(); ++c) {
            auto e = l.cols[c];
            y[e.child].add(w[c], match(observed,e.byte));
        }
        return y;
    }
    Weights backward(int t, const Weights& y, int observed) const {
        const auto& l = layers[t];
        Weights w(l.cols.size());
        for (size_t c = 0; c < w.size(); ++c) {
            auto e = l.cols[c];
            w[c].add(y[e.child], match(observed,e.byte));
        }
        return l.step(w,false,walk);
    }
    static int draw(const Weights& weights, std::mt19937_64& rng) {
        Mass sum;
        for (auto& w : weights) sum.add(w);
        if (sum.zero()) throw std::domain_error("unsupported evidence");
        auto z = Mass::below(sum,rng);
        for (int i = 0; i < int(weights.size()); ++i) {
            if (z < weights[i]) return i;
            z -= weights[i];
        }
        throw std::logic_error("invalid draw");
    }
public:
    // Use stride 1 for overlapping stream windows, width for disjoint records.
    static Model fit(const Bytes& data, int width, int stride, int walk=64, int noise=1) {
        if (width < 1 || size_t(width) > data.size() || stride < 1 || stride > width)
            throw std::invalid_argument("need a complete record and stride in 1..width");
        if (stride == width && data.size()%width)
            throw std::invalid_argument("partial final record");
        size_t n = 1+(data.size()-width)/stride;
        if (n > limit) throw std::length_error("too many windows");
        Model m(walk,noise,int(n));
        std::vector<size_t> starts(n);
        for (size_t i = 0; i < n; ++i) starts[i] = i*stride;
        auto p = data.data();
        std::sort(starts.begin(), starts.end(), [&](size_t x, size_t y) {
            return std::lexicographical_compare(p+x,p+x+width,p+y,p+y+width);
        });
        std::vector<std::vector<Raw>> trie(width);
        for (auto start : starts) {
            int parent = 0;
            for (int t = 0; t < width; ++t) {
                auto& level = trie[t];
                int b = data[start+t];
                if (level.empty() || level.back().parent != parent || level.back().byte != b)
                    level.push_back({parent,b,0});
                ++level.back().n;
                parent = int(level.size()-1);
            }
        }
        std::vector<int> child;
        m.layers.resize(width);
        for (int t = width-1; t >= 0; --t) {
            m.layers[t] = quotient(trie[t],child);
            std::vector<Raw>().swap(trie[t]);
        }
        return m;
    }
    int width() const { return int(layers.size()); }
    int states(int t) const { return t == width() ? 1 : layers.at(t).rows; }
    int prefixes(int t) const { return layers.at(t).prefixes; }
    bool rounded(int t) const { return layers.at(t).rounded; }
    int records() const { return windows; }
    int sharing() const { return walk; }
    int errorRate() const { return noise; }
    // The empirical role trace is diagnostic only. Inference sums latent paths.
    int role(const Bytes& prefix) const {
        if (prefix.size() > layers.size()) throw std::invalid_argument("prefix too long");
        int state = 0;
        for (size_t t = 0; t < prefix.size(); ++t) {
            const auto& l = layers[t];
            int next = -1;
            for (auto& a : l.arcs)
                if (a.i == state && l.cols[a.c].byte == prefix[t]) {
                    next = l.cols[a.c].child;
                    break;
                }
            if (next < 0) return -1;
            state = next;
        }
        return state;
    }
    // Return exact integer weights. Divide by their sum for probabilities.
    Weights predict(const Mask& m, int target) const {
        check(m);
        if (target < 0 || target >= width() || m[target] != -1)
            throw std::invalid_argument("target must be hidden");
        Weights x{1};
        for (int t = 0; t < target; ++t) x = advance(t,x,m[t]);
        auto w = layers[target].step(x,true,walk);
        int last = width()-1;
        while (last > target && m[last] < 0) --last;
        Weights y(states(last+1),Mass(1));
        for (int t = last; t > target; --t) y = backward(t,y,m[t]);
        Weights out(256);
        Mass base;
        for (size_t c = 0; c < w.size(); ++c) {
            auto e = layers[target].cols[c];
            Mass joint = w[c]*y[e.child];
            base.add(joint,noise);
            out[e.byte].add(joint,(256-noise)*256);
        }
        bool any = false;
        for (auto& z : out) { z.add(base); any |= !z.zero(); }
        if (!any) throw std::domain_error("unsupported evidence");
        return out;
    }
    Weights next(const Bytes& history) const {
        int keep = int(std::min(history.size(),layers.size()-1));
        Mask m(width(),-1);
        std::copy(history.end()-keep,history.end(),m.begin());
        return predict(m,keep);
    }
    uint8_t generate(const Bytes& history, std::mt19937_64& rng) const {
        return uint8_t(draw(next(history),rng));
    }
    // One posterior draw of a whole packet, preserving every observed byte.
    Bytes sample(const Mask& m, std::mt19937_64& rng) const {
        check(m);
        std::vector<Weights> tail(width()+1);
        int last = width()-1;
        while (last >= 0 && m[last] < 0) --last;
        if (last >= 0) {
            tail[last+1].assign(states(last+1), Mass(1));
            for (int t = last; t > 0; --t) tail[t] = backward(t,tail[t+1],m[t]);
        }
        int s = 0;
        Bytes out;
        for (int t = 0; t < width(); ++t) {
            const auto& l = layers[t];
            Weights x(l.rows);
            x[s] = 1;
            auto w = l.step(x,true,walk);
            for (size_t c = 0; c < w.size(); ++c) {
                auto e = l.cols[c];
                Mass v;
                v.add(w[c],match(m[t],e.byte));
                w[c] = t < last ? v * tail[t+1][e.child] : std::move(v);
            }
            auto e = l.cols[draw(w,rng)];
            s = e.child;
            int b = e.byte;
            if (m[t] >= 0) b = m[t];
            else if (noise && int(rng() & 255) < noise) b = int(rng() & 255);
            out.push_back(uint8_t(b));
        }
        return out;
    }

    // V1 stores integer tables. Save counts, not expanded examples or inference caches.
    std::vector<int32_t> pack() const {
        std::vector<int32_t> v{1,width(),walk,noise,windows};
        for (const auto& l : layers) {
            v.insert(v.end(),{l.rows,l.prefixes,int(l.arcs.size())});
            for (const auto& a : l.arcs) {
                auto e = l.cols[a.c];
                v.insert(v.end(),{a.i,e.byte,e.child,a.n});
            }
        }
        return v;
    }
    static Model unpack(const std::vector<int32_t>& v) {
        const char* error = "invalid context table";
        if (v.size() < 5 || v[0] != 1 || v[1] < 1 || size_t(v[1]) > (v.size()-5)/7)
            throw std::invalid_argument(error);
        Model m(v[2],v[3],v[4]);
        size_t p = 5;
        for (int t = 0; t < v[1]; ++t) {
            if (p+3 > v.size()) throw std::invalid_argument(error);
            Layer l;
            l.rows = v[p++]; l.prefixes = v[p++];
            int n = v[p++];
            if (l.rows < 1 || l.rows > l.prefixes || l.prefixes > m.windows ||
                n < l.rows || n > m.windows || size_t(n) > (v.size()-p)/4 ||
                (!t && l.prefixes != 1)) throw std::invalid_argument(error);
            if (t && m.layers.back().arcs.size() > size_t(l.prefixes))
                throw std::invalid_argument(error);
            auto end = p+size_t(n)*4;
            int next = t+1 == v[1] ? 1 : v.at(end);
            if (next < 1 || next > n) throw std::invalid_argument(error);
            std::map<std::pair<int,int>,int> columns;
            int sum = 0, row = -1, byte = -1;
            std::vector<bool> seen(next);
            while (p < end) {
                int i = v[p], b = v[p+1], child = v[p+2], count = v[p+3];
                if (i < 0 || i < row || i > row+1 || i >= l.rows || b < 0 || b > 255 ||
                    (row == i && byte >= b) || child < 0 || child >= next ||
                    count < 1 || count > m.windows-sum) throw std::invalid_argument(error);
                auto [it,added] = columns.emplace(std::make_pair(b,child),int(l.cols.size()));
                if (added) l.cols.push_back({b,child});
                l.arcs.push_back({i,it->second,count});
                seen[child] = true;
                row = i; byte = b; sum += count; p += 4;
            }
            if (row != l.rows-1 || sum != m.windows ||
                std::find(seen.begin(),seen.end(),false) != seen.end())
                throw std::invalid_argument(error);
            l.compile();
            m.layers.push_back(std::move(l));
        }
        if (p != v.size()) throw std::invalid_argument(error);
        return m;
    }
};
}  // namespace ctx
