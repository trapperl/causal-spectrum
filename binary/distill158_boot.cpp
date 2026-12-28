// Study 158. One row per original, never one row per window. Each replicate
// sums the same sampled originals in all 18 question and 11 model columns.
#include <cstdint>
#include <limits>
#include <random>

namespace {
constexpr std::uint64_t width = 18 + 11;
constexpr std::uint64_t repeats = 10000;
constexpr std::int64_t max_sources = 13730;
// Each source supplies two windows of six Brier losses in [0, 2*10^9].
constexpr std::int64_t max_entry = 2LL * 6 * 2000000000;
static_assert(max_entry <= std::numeric_limits<std::int64_t>::max() / max_sources);
}

extern "C" int distill158_boot(const std::int64_t* rows, std::uint64_t n,
                              std::uint64_t columns, std::int64_t* sums,
                              std::uint64_t replicates) {
    if (!rows || !sums || !n || n > max_sources ||
        columns != width || replicates != repeats) return 1;
    for (std::uint64_t i = 0; i < n * width; ++i)
        if (rows[i] < -max_entry || rows[i] > max_entry) return 2;

    // Reset the standardized generator on every invocation. Discard the first
    // 2^64 mod n possible words so each index has the same number of preimages.
    std::mt19937_64 random(15804);
    const std::uint64_t threshold = (std::uint64_t{0} - n) % n;
    for (std::uint64_t r = 0; r < repeats; ++r) {
        std::int64_t total[width] = {};
        for (std::uint64_t j = 0; j < n; ++j) {
            std::uint64_t word;
            do { word = random(); } while (word < threshold);
            const auto* row = rows + (word % n) * width;
            for (std::uint64_t c = 0; c < width; ++c) total[c] += row[c];
        }
        for (std::uint64_t c = 0; c < width; ++c) sums[r * width + c] = total[c];
    }
    return 0;
}
