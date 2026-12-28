// 161. One continuous stream per rival, one ordered answer pair per original.
// Row zero is observed. Each remaining row is a fresh permutation of that row.
// Return only pooled ordered-match numerators, summed over the six questions,
// separately for each map, half and group. Python supplies exact denominators.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Index = std::uint16_t;
using Count = std::uint32_t;
using Word = std::uint64_t;
using std::size_t;
constexpr size_t groups = 17, cells = 2*groups;
constexpr size_t max_n = 16384;  // 6*n*(n-1) fits in Count
using Joint = std::array<Count, 16>;

// The four joint bins for each of four answers to each of six bit pairs.
constexpr auto marginals() {
    std::array<std::array<unsigned, 4>, 24> bins{};
    size_t at = 0;
    for (unsigned a = 0; a < 4; ++a)
        for (unsigned b = a+1; b < 4; ++b)
            for (unsigned v = 0; v < 4; ++v) {
                size_t j = 0;
                for (unsigned y = 0; y < 16; ++y)
                    if (((y >> a & 1u) | ((y >> b & 1u) << 1)) == v)
                        bins[at][j++] = y;
                ++at;
            }
    return bins;
}
constexpr auto bins = marginals();

Count matches(const Joint& h) {
    Count result = 0;
    for (const auto& b : bins) {
        const Count m = h[b[0]] + h[b[1]] + h[b[2]] + h[b[3]];
        if (m > 1) result += m*(m-1);
    }
    return result;
}

constexpr Word threshold(Word k) { return (Word{0} - k) % k; }

template<class Engine>
size_t uniform_index(Engine& rng, Word k, Word reject) {
    Word r;
    do { r = rng(); } while (r < reject);
    return static_cast<size_t>(r % k);
}
}  // namespace

extern "C" int d161_rejection_check() noexcept {
    // For k=10 discard 0..5, then accept 6. Exercise the rare rejection path.
    Word next = 0;
    auto engine = [&next]() { return next++; };
    const auto j = uniform_index(engine, 10, threshold(10));
    return (j == 6 && next == 7 && threshold(8) == 0) ? 0 : 1;
}

extern "C" int d161_permute(size_t n, size_t maps, const Byte *routes,
                             const Byte *actual, const Byte *picks,
                             const Index *order, size_t blocks, const Index *offset,
                             Word seed, size_t draws, Count *out) noexcept {
    if (!n || n > max_n || !maps || maps > 4 || !blocks || blocks > n ||
        offset[0] != 0 || offset[blocks] != n || draws > 7999) return 1;
    try {
        std::vector<Byte> seen(n), initial(n), pairs(n), address(2*n*maps);
        std::vector<Word> reject(n+1);
        for (size_t k = 2; k <= n; ++k) reject[k] = threshold(k);
        for (size_t g = 0; g < blocks; ++g)
            if (offset[g] >= offset[g+1]) return 2;
        // Index in lexicographic stratum order. The destination routing never
        // changes, even when the donor and recipient choose opposite sides.
        for (size_t j = 0; j < n; ++j) {
            const size_t i = order[j];
            if (i >= n || seen[i] || picks[i] > 1 ||
                actual[2*i] >= 16 || actual[2*i+1] >= 16) return 3;
            seen[i] = 1;
            initial[j] = static_cast<Byte>(actual[2*i] | (actual[2*i+1] << 4));
            for (size_t m = 0; m < maps; ++m)
                for (size_t side = 0; side < 2; ++side) {
                    const Byte r = routes[2*(m*n+i)+side];
                    if (r >= groups) return 4;
                    address[2*(m*n+j)+side] = static_cast<Byte>((picks[i]^side)*groups + r);
                }
        }
        std::mt19937_64 rng(seed);
        for (size_t draw = 0; draw <= draws; ++draw) {
            pairs = initial;
            if (draw) {
                for (size_t g = 0; g < blocks; ++g) {
                    const size_t start = offset[g];
                    for (size_t k = offset[g+1] - start; k > 1; --k) {
                        const size_t j = uniform_index(rng, k, reject[k]);
                        std::swap(pairs[start+k-1], pairs[start+j]);
                    }
                }
            }
            for (size_t m = 0; m < maps; ++m) {
                std::array<Joint, cells> table{};
                const auto *dest = address.data() + 2*m*n;
                for (size_t j = 0; j < n; ++j) {
                    ++table[dest[2*j]][pairs[j] & 15u];
                    ++table[dest[2*j+1]][pairs[j] >> 4];
                }
                for (const auto& row : table) *out++ = matches(row);
            }
        }
        return 0;
    } catch (...) {
        return 5;
    }
}
