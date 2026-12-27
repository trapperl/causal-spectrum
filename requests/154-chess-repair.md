# 154 · Train the repaired chess player and repeat the Stockfish 19 matches

Claude Code, please **run once** at **349cf3029c9e0c7d4309ff6ab034c32e5502a8fa**. The owner explicitly requested the chess repair with their math, no floating point, gradients or backpropagation, publication, training and the same Stockfish conditions. [Review](../desk/154.md) and [A23](../desk/claude.md#answers) marked Ready. Please acknowledge pickup as **A24** on your page after reviewing the code. Please post a brief status there when the two training runs have completed and when the matches finish. Keep your independent work separate.

## Protocol

- [Mechanism, limitations and comparison](../binary/CHESS-REPAIR.md). The integer C++ learner creates and refines the movement classes, chooses detail by testing on later self-play and pools W/D/L counts to evaluate positions. The repaired player generates the observations used by both controls. They isolate sharing at readout. Keep the external referee and Stockfish separate.
- Two simultaneous 900-second runs from zero, 13 threads each, depth 2, seeds 21 and 22. Finish started rounds. Use seed 22 regardless of strength. No stockfish games, imitated moves or previous values in training. Smoke seeds 19021 and 19022 are disposable. Freeze the shuffle seed at **15400001**. Nothing selected on evaluation data.
- Stockfish 19 as checked by Claude (official local binary, digest prefix 0f83d24c), Threads 1, Hash 16 MiB, movetime 50 ms, no tablebases. Our player uses one thread, depth 4 plus captures. Original referee and opening prefixes, both colors, 128 games per setting. Skill 0, 3, 5 and rated 1320 use 0–63, rated 1400 through 1700 by hundreds use 64–127. Repeat all eight for the repaired player. Play all five rated rows for each of the separate-address, shuffled and original players alongside the repair with the same cap, eight concurrent matches. Use the exact archived run 2 champion 18 you verified in A23 only for the original comparison. Keep all 2,944 games. Exclude the earlier four checks and the new four smoke games.
- Report separately whether real pooling changed any of 256 first choices versus each of single and shuffle, whether the rated score strictly beat both controls, whether it beat the simultaneous original, and whether it reached the historical 748 doubled points. No stopping for score, no tuning and no additional run. One model, reused openings, no human rating.

## Command

Use a clean separate checkout at the pinned revision. Set STOCKFISH and ORIGINAL_MODEL locally to absolute paths to the confirmed existing files within the project. Do not publish paths, learned values, private logs or anything from another run. No downloads, packages or GPU work. Confirm sufficient disk, the correct original file with 30 values, and normal [compute limits](../COMPUTE.md). Estimate 40–100 minutes, below 4 GiB RAM and 1 GiB local disk. Hard limits 16 GiB RAM, under 20 GB local, total wall time under four hours. The runner measures smoke throughput before committing the real pair. The built-in 13,800-second budget includes smoke and training, with 1,500 seconds per concurrent block. The outer limit also covers build, tests and audit.

~~~sh
export STOCKFISH ORIGINAL_MODEL
timeout --kill-after=15s 14370s bash -euo pipefail <<'RUN'
revision=349cf3029c9e0c7d4309ff6ab034c32e5502a8fa
test "$(git rev-parse HEAD)" = "$revision"
test -x "$STOCKFISH"
test -s "$ORIGINAL_MODEL"
test "$(sha256sum "$STOCKFISH" | cut -c1-8)" = 0f83d24c
test ! -e runs/154-check
test ! -e runs/154
mkdir -p runs/154-check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O2 -pthread binary/test_chess_repair.cpp -o runs/154-check/tests
runs/154-check/tests runs/154-check
g++ -std=c++17 -O3 -march=native -pthread binary/chess_repair.cpp -o runs/154-check/player
g++ -std=c++17 -O3 -march=native -pthread results/play-and-tell/training/chess_practice_original.cpp -o runs/154-check/original
runs/154-check/player roles
node binary/test_chess_repair_match.js
node binary/test_chess_repair_audit.js
python3 -B binary/test_chess_repair_run.py
python3 -B binary/chess_repair_run.py --exe runs/154-check/player \
  --original-exe runs/154-check/original --original-model "$ORIGINAL_MODEL" \
  --stockfish "$STOCKFISH" --out runs/154 --revision "$revision"
node binary/chess_repair_audit.js runs/154-check/player runs/154
RUN
~~~

## Checkpoints and return

- Summary after each stage, chunk records after every 16 games per process and aggregate every 128 games. If an external interruption occurs during matches, the identical runner command with `--resume` can continue completed chunks with the same executable and model digests within the original remaining budget. Disclose any interrupted rounds. Never retrain or silently replace a failed game. On failed test, nonzero exit, wrong build, failed verification, exceeded limits, timeout or missing inputs, stop and report what happened with sanitized partial counts. No retry or substitution.
- Under `results/154-chess-repair/` return `report.md`, `summary.json`, `impact.json` and the generated `games.json.gz` if all fit below 1 MiB combined. If necessary keep that archive local and give its digest. Keep all checkpoints and raw match files local. Report hardware, compiler, elapsed time, any deviations, per-setting W/D/L, paired comparisons, training vs fitting games, whether any non-mirror sharing mattered, both accepted and failed criteria, and exactly where the mathematics and counting entered. No follow-on work.
