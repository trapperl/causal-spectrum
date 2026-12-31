# 182 · Exact literal block reuse cannot reach the 17 GiB budget

**Excluded.** Even the most generous bound for literal reuse leaves at least 65,371,856,128 bytes, which is **47,118,245,120 bytes above** the 18,253,611,008-byte limit. Whole vectors have no repeats at all, ordered or permuted with signs. CPU-only survey, status `checked`. Metrics: [metrics.json](metrics.json).

## Run

| | |
|---|---|
| Pin | `6209179` |
| Qwen revision | `9216db5` |
| Tests | 234 of 234 CPU, 0 skipped |
| Coverage | 707 of 707 tensors, 32,762,123,264 of 32,762,123,264 parameters, both orientations |
| Time | 569 s (source verify 53, BF16 scan 439, distinct counts 77) |
| Peaks | host 11.36 GB, no GPU; disk 65.75 GB combined, no fingerprint spill |

## Reuse bound

| Family | Length | Occurrences | Distinct at least | Excess at most | Savings at most |
|---|---|---|---|---|---|
| Ordered whole vectors | 1,024 | 655,360 | 655,360 | 0 | 0 |
| Ordered whole vectors | 5,120 | 6,398,720 | 6,398,720 | 0 | 0 |
| Ordered whole vectors | 8,192 | 655,360 | 655,360 | 0 | 0 |
| Ordered whole vectors | 25,600 | 983,040 | 983,040 | 0 | 0 |
| Ordered whole vectors | 151,936 | 10,240 | 10,240 | 0 | 0 |
| Permuted, signed whole vectors | 1,024 | 655,360 | 655,360 | 0 | 0 |
| Permuted, signed whole vectors | 5,120 | 6,398,720 | 6,398,720 | 0 | 0 |
| Permuted, signed whole vectors | 8,192 | 655,360 | 655,360 | 0 | 0 |
| Permuted, signed whole vectors | 25,600 | 983,040 | 983,040 | 0 | 0 |
| Permuted, signed whole vectors | 151,936 | 10,240 | 10,240 | 0 | 0 |
| Permuted, signed aligned chunks | 32 | 2,047,590,400 | 2,045,684,148 | 1,906,252 | 122,000,128 |
| Permuted, signed aligned chunks | 128 | 511,897,600 | 511,778,888 | 118,712 | 30,390,272 |

Total savings at most 152,390,400 bytes (0.23% of the original). Minimum bytes 65,371,856,128 against a limit of 18,253,611,008.

The chunk excess matches the chance level for fingerprint collisions almost exactly, so the number of truly repeated chunks is consistent with zero. With 40-bit keys, 2,047,590,400 random 32-word chunks would give about 1,906,586 colliding pairs by chance, against 1,906,252 counted. Collisions only favor reuse, so the true savings are at or below the bound.

## Zero-order rates (context only, not a bound)

| Measure | Bits per weight |
|---|---|
| Joint 16-bit word | 10.544 |
| Sign + exponent + fraction, separately | 10.590 |
| Sign | 1.000 |
| Exponent | 2.617 |
| Fraction | 6.972 |

The ideal joint zero-order size is 43.18 GB (66% of raw). The 17 GiB budget averages 4.457 bits per weight.

## Scope

This bound covers literal reuse only: whole vectors and aligned blocks of 32 and 128 words, ordered or with arbitrary permutation and independent signs, with free metadata and separate 16-bit representatives. It does not bound other exact codes, algebraic structure, variable or overlapping blocks, or behavioral substitutions. No weights, fingerprints, tensor identities or private state are published.
