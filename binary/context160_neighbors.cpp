// 160. Exact neighbor identities, independent of labels. Bank indices refer to
// the caller's restricted 158 tie order. Retain only each bucket's first 31
// records, but count ALL records to measure ties at the selection boundary.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" int d160_neighbors(const std::uint32_t *bank, std::size_t n,
                                const std::uint32_t *query, std::size_t m,
                                std::uint16_t *donors, std::uint16_t *tied,
                                std::uint8_t *radius, std::uint8_t *taken) noexcept {
    constexpr unsigned k = 31;
    static_assert(sizeof(unsigned) >= sizeof(std::uint32_t));
    if (n < k || n > std::numeric_limits<std::uint16_t>::max()) return 1;
    for (std::size_t i = 0; i < m; ++i) {
        unsigned counts[33] = {};
        std::uint16_t first[33][k];
        const auto q = query[i];
        for (unsigned j = 0; j < n; ++j) {
            const auto d = __builtin_popcount(unsigned(bank[j] ^ q));
            const unsigned pos = counts[d]++;
            if (pos < k) first[d][pos] = static_cast<std::uint16_t>(j);
        }
        unsigned used = 0;
        for (unsigned d = 0; d <= 32; ++d) {
            const unsigned take = std::min(k - used, counts[d]);
            std::copy_n(first[d], take, donors + k*i + used);
            used += take;
            if (used == k) {
                radius[i] = static_cast<std::uint8_t>(d);
                tied[i] = static_cast<std::uint16_t>(counts[d]);
                taken[i] = static_cast<std::uint8_t>(take);
                break;
            }
        }
        if (used != k) return 2;
    }
    return 0;
}
