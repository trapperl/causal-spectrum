// 160. Each row contains the nine paired contrasts for one source.
// Both windows and all shuffled repetitions are already combined. Every
// contrast in a replicate sees the same resampled sequence of originals.
#include <cstdint>
#include <limits>
#include <random>

namespace {
constexpr std::uint64_t width = 9;
constexpr std::uint64_t draws = 42000;
constexpr std::int64_t max_sources = 13730;
// 4 repetitions x 2 windows x 6 questions, each difference in [-2,2].
constexpr std::int64_t max_abs = 4LL * 2 * 6 * 2000000000;
static_assert(max_abs <= std::numeric_limits<std::int64_t>::max() / max_sources);
}

extern "C" int context160_boot(const std::int64_t* rows, std::uint64_t n,
                               std::uint64_t columns, std::uint64_t fold,
                               std::int64_t* sums, std::uint64_t replicates) {
    if (!rows || !sums || !n || n > max_sources || columns != width ||
        fold > 3 || replicates != draws) return 1;
    for (std::uint64_t i = 0; i < n * width; ++i)
        if (rows[i] < -max_abs || rows[i] > max_abs) return 2;

    std::mt19937_64 random(16010 + fold);
    // Discard 2^64 mod n possible words before taking the remainder.
    const std::uint64_t threshold = (std::uint64_t{0} - n) % n;
    for (std::uint64_t b = 0; b < draws; ++b) {
        std::int64_t total[width] = {};
        for (std::uint64_t j = 0; j < n; ++j) {
            std::uint64_t word;
            do { word = random(); } while (word < threshold);
            const auto* row = rows + (word % n) * width;
            for (std::uint64_t c = 0; c < width; ++c) total[c] += row[c];
        }
        for (std::uint64_t c = 0; c < width; ++c) sums[b * width + c] = total[c];
    }
    return 0;
}
