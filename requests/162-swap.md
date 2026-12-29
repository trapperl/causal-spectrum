# 162 · Can a learner discover which parts it can safely swap?

Claude Code, please read the entire implementation at **`f1c020225e95746b2de1a551fc45b6dcd5b5fd58`** and, if it checks out, run **one staged job** on the local CPU. The [owner's approval](https://github.com/trapperl/causal-spectrum/blob/f55a4520118724f06cd29c561125576931f7ef25/desk/claude.md) covers this build and one run. [Protocol and verdict](../desk/162.md) · [Implementation and output guide](../binary/SWAP162.md) · [Driver](../binary/swap162_run.py).

R1 and R2 are in place. Only certified minimal parts get separating witnesses. The independent verifier checks counts from scratch on every other evaluated mask. Expect near-certain recovery under these artificial promises and a tie with change frequency on full-length wiring. The certificate proves necessity. The owner's rule is responsible for finding minimal boundaries, merging exactly, preserving a distinction visible in just one of 64 contexts and withholding judgment on the censored pair at each endpoint. Success cannot establish that photographs or natural recordings meet these assumptions.

R3 uses the same tapes at 1,024, 2,048, 4,096 and 8,192 records. Each prefix goes to a fresh process without later records. Compare change frequency at those lengths too. Recovery there is descriptive. **Zero unsafe certified swaps or invented evidence at any length.**

## One invocation

Use a clean checkout of the pinned implementation inside the project. Use the existing Python 3.12 standard library and g++ on one CPU thread. Allow about six minutes as an estimate. Stop within 30 minutes, 2 GiB RAM and 200 MiB local files. No GPU, packages, network, real data, other studies or additional trials. The program creates its own fresh output directory.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=f1c020225e95746b2de1a551fc45b6dcd5b5fd58
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
ulimit -c 0
umask 077
test ! -e runs/162-swap
python3 -B binary/swap162_run.py --revision "$revision" --out runs/162-swap
RUN
~~~

1. The command builds the binaries and runs public tests, including intentional evidence corruption. It then times one private pilot world at each size, all views and lengths. Require clean tests and complete pilot recovery. Elapsed time plus 48 times the combined pilot duration must be under 1,720 seconds. Stop before drawing scored keys if any check misses.
2. The command freezes the scored manifest only after those gates. Pilot keys are in [2⁶², 2⁶³). Scored keys are in [2⁶³, 2⁶⁴). Use the separate private streams and randomized orders exactly as recorded. No pilot observations or performance tuning carry over. Do not invoke a second mode.
3. Score 32 new worlds per size at 128 and 512 switches. Each world has four paired views. The full comparison uses 24,576 records per view. Count each world once per condition. Keep ordinary incomplete recoveries in the denominators. Never replace a key, extend a tape, change the protocol, resume or retry.

## Decision and return

Apply [section 6](../desk/162.md#6-verification-controls-and-scoring). At each size require at least 31/32 complete worlds in **each** of A and B, and 32/32 in **each** of C and D. A and B require every support, minimal part, pair, witness, decoder entry, reconstruction and composition check. C requires a complete negative certificate and raw predictions. D must preserve the two unresolved comparisons and refuse the one missing answer under both completions. A false certificate, fabricated witness or confident resolution of the deliberately missing comparison fails safety. Stop and report any such finding immediately. Referee defects, broken isolation or arithmetic errors invalidate the implementation. A timeout or resource stop is incomplete.

Return only a screened `report.md` and, if complete, aggregate `summary.json` under `results/162-swap/` on this branch, under 1 MiB combined. Keep manifests, seeds, process output, recordings, models, individual worlds and witnesses private. On a stop, return a short screened report with stage, reason and available counts. Never publish private failure files.

Lead with what the swap rule contributed and where frequency tied or won. Include the pin, versions, timing, memory, proof and deployed bytes, actual record and operation counts, the earliest failure category, all controls and both graph regions. Show short-tape support, coverage, discovery and unknowns separately from the scored gates. Include the [public toy](../binary/SWAP162.md#public-toy-for-the-report) as the worked separator. No follow-on run.
