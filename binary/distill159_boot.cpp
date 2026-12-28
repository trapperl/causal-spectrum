// One row per original, containing 10 sums over its two windows and six
// questions. All models receive exactly the same resampled row indices.
#include <cstdint>
#include <limits>
#include <random>

namespace {
constexpr std::uint64_t width = 10;
constexpr std::uint64_t draws = 42000;
constexpr std::int64_t max_sources = 13730;
constexpr std::int64_t max_loss = 12LL * 2000000000;
static_assert(max_loss <= std::numeric_limits<std::int64_t>::max() / max_sources);
}

extern "C" int distill159_boot(const std::int64_t* rows, std::uint64_t n,
                              std::uint64_t columns, std::uint64_t fold,
                              std::int64_t* sums, std::uint64_t replicates) {
    if (!rows || !sums || !n || n > max_sources || columns != width ||
        fold > 3 || replicates != draws) return 1;
    for (std::uint64_t i = 0; i < n * width; ++i)
        if (rows[i] < 0 || rows[i] > max_loss) return 2;

    // Reject the lowest (2^64 mod n) words before applying modulo.
    std::mt19937_64 random(15910 + fold);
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
