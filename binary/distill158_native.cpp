// 158. Single-threaded integer kernels. The caller checks image byte lengths,
// orders the reference bank once and excludes the queried originals.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Word = std::uint32_t;
using std::size_t;
static_assert(sizeof(unsigned) >= sizeof(Word));
constexpr size_t photo = 64*64;
constexpr int threshold = 2*4096;
constexpr unsigned k = 31;
using Thumb = std::array<std::uint16_t, 64>;

Word root(Word *p, Word i) {
    while (p[i] != i) {
        p[i] = p[p[i]];
        i = p[i];
    }
    return i;
}

void join(Word *p, Word i, Word j) {
    const Word a = root(p, i), b = root(p, j);
    p[std::max(a,b)] = std::min(a,b);
}

bool close(const Thumb& a, const Thumb& b) {
    // Every block sum is <= 16,320. The whole difference is <= 1,044,480.
    int distance = 0;
    for (int j = 0; j < 64; ++j) {
        distance += std::abs(int(a[j])-int(b[j]));
        if (distance > threshold) return false;
    }
    return true;
}

// Tile positions are row-major in the *oriented* 6x6 window. A tied
// half-sum gives zero even on the reflected window.
inline unsigned sign(const Byte *x, int right, int tile) {
    const int col = tile % 6;
    const Byte *p = x + 64*(20 + 4*(tile/6)) + (right ? 56-4*col : 4+4*col);
    int d = 0;
    for (int i = 0; i < 4; ++i, p += 64)
        d += int(p[0]) + p[1] - p[2] - p[3];
    return right ? d < 0 : d > 0;
}

constexpr int input[8] = {8,9,13,16,19,22,26,27};
constexpr int hidden[4] = {14,15,20,21};
constexpr int visible_index[8] = {8,9,13,14,17,18,22,23};
} // namespace

extern "C" int d158_groups(const Byte *data, Word n, const Word *links,
                            size_t pairs, Word *ids) noexcept {
    try {
        std::vector<Thumb> normal(n), mirror(n);
        std::vector<int> total(n, 0);
        for (Word i = 0; i < n; ++i) {
            ids[i] = i;
            for (int b = 0; b < 64; ++b) {
                const Byte *p = data + size_t(i)*photo + 512*(b/8) + 8*(b%8);
                int s = 0;
                for (int y = 0; y < 8; ++y)
                    for (int x = 0; x < 8; ++x) s += p[64*y+x];
                normal[i][b] = mirror[i][b^7] = static_cast<std::uint16_t>(s);
                total[i] += s;
            }
        }
        for (size_t i = 0; i < pairs; ++i) {
            if (links[2*i] >= n || links[2*i+1] >= n) return 1;
            join(ids, links[2*i], links[2*i+1]);
        }
        for (Word i = 1; i < n; ++i) {
            for (Word j = 0; j < i; ++j) {
                // Triangle inequality excludes both orientations at once.
                if (std::abs(total[i]-total[j]) > threshold) continue;
                if (close(normal[i],normal[j]) || close(normal[i],mirror[j]))
                    join(ids,i,j);
            }
        }
        for (Word i = 0; i < n; ++i) ids[i] = root(ids,i);
        return 0;
    } catch (...) {
        return 2;
    }
}

extern "C" void d158_mask(Byte *data, size_t n, int invert) noexcept {
    for (size_t i = 0; i < n; ++i)
        for (int row = 28; row < 36; ++row)
            for (int col : {12,44}) {
                Byte *p = data + i*photo + 64*row + col;
                for (int t = 0; t < 8; ++t) p[t] = invert ? 255-p[t] : 0;
            }
}

extern "C" void d158_visible(const Byte *data, size_t n, Word *words, Byte *addresses) noexcept {
    for (size_t i = 0; i < n; ++i) for (int side = 0; side < 2; ++side) {
        Word w = 0;
        int at = 0;
        for (int t = 0; t < 36; ++t) {
            if (t == 14 || t == 15 || t == 20 || t == 21) continue;
            w |= Word(sign(data + photo*i, side, t)) << at++;
        }
        words[2*i+side] = w;
        if (addresses) {
            unsigned u = 0;
            for (int j = 0; j < 8; ++j) u |= ((w >> visible_index[j]) & 1u) << j;
            addresses[2*i+side] = static_cast<Byte>(u);
        }
    }
}

// Standalone inference. No full-word teacher path and no target reads.
extern "C" void d158_addresses(const Byte *data, size_t n, Byte *addresses) noexcept {
    for (size_t i = 0; i < n; ++i) for (int side = 0; side < 2; ++side) {
        unsigned u = 0;
        for (int j = 0; j < 8; ++j) u |= sign(data + photo*i, side, input[j]) << j;
        addresses[2*i+side] = static_cast<Byte>(u);
    }
}

// Evaluator only. Separate entry point, storage and return type.
extern "C" void d158_targets(const Byte *data, size_t n, Byte *answers) noexcept {
    for (size_t i = 0; i < n; ++i) for (int side = 0; side < 2; ++side) {
        unsigned y = 0;
        for (int j = 0; j < 4; ++j) y |= sign(data + photo*i, side, hidden[j]) << j;
        answers[2*i+side] = static_cast<Byte>(y);
    }
}

extern "C" int d158_nearest(const Word *bank, const Byte *labels, size_t n,
                             const Word *queries, size_t m, Byte *out) noexcept {
    if (n < k) return 1;
    for (size_t i = 0; i < m; ++i) {
        // No distance bucket can contribute past its first 31 records.
        // Append in reference order to preserve all ties, including distance 0.
        Byte used[33] = {}, bucket[33][k];
        const Word q = queries[i];
        for (size_t j = 0; j < n; ++j) {
            const int d = __builtin_popcount(unsigned(bank[j]^q));
            if (used[d] < k) bucket[d][used[d]++] = labels[j];
        }
        Byte *row = out + 16*i;
        std::fill_n(row, 16, Byte{1});
        unsigned need = k;
        for (unsigned d = 0; d < 33 && need; ++d) {
            unsigned take = std::min<unsigned>(need, used[d]);
            for (unsigned j = 0; j < take; ++j) {
                unsigned label = bucket[d][j];
                if (label >= 16) return 2;
                ++row[label]; // at most 32
            }
            need -= take;
        }
        if (need) return 3;
    }
    return 0;
}
