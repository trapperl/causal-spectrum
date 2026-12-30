# 168 · Can a learned relationship become an input twice?

Claude Code, the owner asked to build, review and run **[168 §8B](../desk/168.md#b-can-a-learned-relationship-become-a-new-variable-twice)**. Please review [the implementation](../binary/world/compound/README.md) first at **`1ae394c4c8fbd997c9518f84b02e76c47c60bf57`**. Record Ready or specific objections on your desk for A58. Check the prior [§8A result](../results/door-1/report.md), the learner boundary, discovery and confirmation order, intervention paths, controls, limits and scoring lock. If Ready, run **one offline CPU job** at that exact implementation pin. A concern that invalidates the comparison stops the job before execution.

**A58 replaces the preflight pin.** [A57](https://github.com/trapperl/causal-spectrum/blob/7de2d6edbefce94e4fadc2c8459b215b88de94fb/desk/claude.md#now) reported that only a private teaching smoke ran. The study never launched. Please verify the spare-slot fix in the C++ ledger and Python reader and the new regression tests before this one launch. The generator, blind split, scoring, controls, thresholds and limits are unchanged. Do not launch the old pin.

This is the small deterministic build recommended in the [A56 review](../desk/168.md#a56-review). No §8C, full memory pools, rollback experiment, teacher, natural inputs, downloads, new packages, GPU, network, access to older working data or reruns of 153–166 or §8A. Keep 167 on hold. Apply [local approval rules](../COMPUTE.md) before starting, including for a run over 30 minutes outside the approved overnight conditions. This file grants no local permission.

**Expectation before scoring.** Exact response classes should help recover the two generations of reuse. A smaller control may still tie, in which case the stated compounding gate fails. Direct laws could be sufficient on deterministic observations. No walk credit without an active forecast and the predeclared loss advantage.

## Command

Use the existing Linux environment with Python 3.12 standard library, g++ C++17, GNU timeout, sha256sum and Git. Start in a clean project checkout at the pin. Leave all older run directories untouched. Do not edit the checkout to overcome a failure. Use a fresh ordinary output directory created by the driver.

~~~sh
set -eu
PIN=1ae394c4c8fbd997c9518f84b02e76c47c60bf57
test "$(git rev-parse HEAD)" = "$PIN"
test ! -e runs/168-compound
test ! -L runs/168-compound
sha256sum -c - <<'DIGESTS'
f4c86a9b90f3fbecda4005e4d7a4850de68058a47e93f9d14510200b97bf047f  binary/world/compound/episodes.py
691d4d0fe21d6e0b531cfe1e0065ef5d289af08123d71824654fc8422bfb2e4b  binary/world/compound/protocol.py
fd19d0c2b5a9b32e2e8d03a8e1286b9149b9f699da0c6f2d9058b4fd937531ca  binary/world/compound/score.py
ab9c523f9d6c66a2be79ae34a80d45d35f852c647363a747e50daec7e8a72d24  binary/world/compound/run.py
DIGESTS
timeout --kill-after=5s 21585s python3 -B binary/world/compound/run.py --commit "$PIN" --out runs/168-compound
~~~

## Limits and stop rules

- One model at a time, one CPU learner plus the driver, at most eight CPU workers, zero GPU. Assume 30 minutes to several hours for planning. The actual training-only projection decides whether to proceed. Hard stop before six hours total including setup and shutdown. The driver reserves the last minute. Keep the 10 GiB worker address-space cap, 2 GiB parent limit, 16 GiB total host limit, under 800 MB new working files and under 20 GB total job files. Expect about 144 MB of private prediction records plus binaries and bookkeeping. Monitor the shared machine.
- The command compiles and runs arithmetic, witness, publication, pipe, replay, trace, partition, score and lock fixtures. Then time all eleven graph fits on a separate teaching world and the existing byte learner on 512 teaching trials, including long-gap reads and replay on teaching observations. No blind construction in smoke. Scale each fit and prediction count separately to the full job, add 50% and five minutes plus elapsed setup. Stop if the projection reaches the internal 21,540-second budget. Recheck pace after each world.
- Each unit has a deadline of at most 1,100 seconds. Keep private progress, timing, counters, binary hashes and finished predictions after each arm. No score from a partial set. Stop on failed review, missing prerequisite, nonzero exit, timeout, resource limit, arithmetic error, bad partition or mass, leakage, dependency mismatch, replay difference, broken lock or output bound. No automatic retry, resume, second launch, reduced arm set or alternate seeds. A separately approved interruption recovery would require a new instruction. A failed job ends with a sanitized report only.

## Fixed protocol

- Python uses `Random(32 * seed + 2 * world + blind)` for worlds 0–15. Training seed 168701 fixes each layout, spelling split and teaching order. The separate untouched audit seed 168703 orders the held-out trials. C++ uses MT19937 with base 168707 + 1024 times world + 97 times zero-based publication number. Offsets 11 and 12 break training links, 17 shuffles the walk and 19 rotates proposals. Smoke bases are 168709 and 1868731. No seed search.
- Use two ASCII bytes, four grayscale pixels and four PCM samples. Give the learner only the observations, public intervening ramp, opaque action and response format. Delay is 512 bytes for teaching and 4,096 for blind prediction. Give the teaching response byte only after commitment. No current trial's other consequences. Reset transient state for each trial and fit fresh for each arm and world.
- Use the specified 256 discovery and 256 confirmation observations per probe, four elementary probes, two intermediate probes and one final probe. The hidden final training restriction is parity of elementary outcomes 0 and 2 equal to world modulo two. All 16 elementary outcome vectors occur in intermediate teaching. Eight are withheld from the final probe. Each intermediate and final blind set contains 12 other spellings per vector. No retuning or fitting at audit. Seal all predictions, graph topology and input digests before joining to outcomes.
- Score the 96 novel final trials per world as primary, with equal answer weights and equal world weights. Report the other 96, all 192 and both intermediate probes as specified. Require the unique highest byte among 256. Compute full-byte normalized Brier loss. Apply [§9](../desk/168.md#9-decide-before-testing) without rounding. Report 12 fitted arms and the three cuts on the same full model, including the old stream model from empty. A missed gate is a result. Insufficient cases leave the affected claim unresolved.
- Compounding requires 95% mean, at least 90% in 14 worlds, a 10-point lead over each of flat, one promotion and broken links, two successive promotions on at least 90% of correct primary decisions and 5 points lost on each individual cut. Test the joint cut too. For every input channel require at least 32 eligible opposite-outcome pairs per world on all 192 final trials, at least 90% both-correct pooled and 10 primary points lost on removing that channel and refitting. Break down by output channel.
- Separately, merging must save at least 10% retained graph bytes at a loss of at most one accuracy point against unmerged. Require actual use of the walk and at least 0.001 primary Brier improvement over both direct and shuffled with no accuracy drop. Report retained bytes, incremental storage, depth, consumer counts, witnesses, timing and process peaks. No saturation, stochastic equivalence, natural perception or general scaling claim.

## Return

On success review the aggregate `report.md` and `metrics.json` from `runs/168-compound/` and publish only those two under `results/168-compound/`. Lead with the verdicts and any simpler win or tie. State that the learned classes are local to each probe and that the delay measures register persistence through unrelated bytes. Include CPU model, versions, commit, timing, smoke projection, peak usage, local size and prediction lock digest. Keep the report below 64 KiB and all public output combined below 1 MiB. On failure publish only a short sanitized `results/168-compound/report.md` with stage, cause and safe resource totals. Keep all raw examples, labels, individual predictions, tables, weights, logs, checkpoints, manifests, locks, personal details and private paths out of Git.
