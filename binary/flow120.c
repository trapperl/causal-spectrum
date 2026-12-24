/* Same operations as scope_flow.Flow.project, with independent boards
   in adjacent lanes. No reassociation or fused multiply-add. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { LANES = 8 };
typedef double Row[LANES];

void project(size_t n, size_t count, size_t steps,
             const int32_t (*restrict send)[3], const double *restrict free_site,
             double *restrict boards, Row *restrict scratch)
{
    Row *mass = scratch, *next = mass + n + 1, *incoming = next + n + 1;
    /* Site n is a missing rival, hence contributes the factor 1. */
    memset(scratch, 0, 3 * (n + 1) * sizeof(Row));
    for (size_t base = 0; base < count; base += LANES) {
        const size_t valid = count - base < LANES ? count - base : LANES;
        for (size_t k = 0; k < valid; ++k)
            for (size_t i = 0; i < n; ++i)
                mass[i][k] = boards[(base + k) * n + i];

        for (size_t t = 0; t < steps; ++t) {
            for (size_t b = 0; b < 2; ++b) {
                memset(incoming, 0, n * sizeof(Row));
                const Row *prior = b ? next : mass;
                /* Accumulate incoming flow in source order, matching bincount. */
                for (size_t i = 0; i < n; ++i) {
                    const int32_t *r = send[b * n + i];
                    const int j = r[0];
                    for (int k = 0; k < LANES; ++k) {
                        double flux = 0.5 * mass[i][k] * (free_site[j] - mass[j][k]);
                        flux *= 1.0 - mass[r[1]][k];
                        flux *= 1.0 - mass[r[2]][k];
                        next[i][k] = prior[i][k] - flux;
                        incoming[j][k] += flux;
                    }
                }
                for (size_t i = 0; i < n; ++i)
                    for (int k = 0; k < LANES; ++k)
                        next[i][k] += incoming[i][k];
            }
            Row *tmp = mass;
            mass = next;
            next = tmp;
        }
        for (size_t k = 0; k < valid; ++k)
            for (size_t i = 0; i < n; ++i)
                boards[(base + k) * n + i] = mass[i][k];
    }
}
