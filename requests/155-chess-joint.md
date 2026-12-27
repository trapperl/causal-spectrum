# 155 · Learn which combinations of facts improve the 154 player's close choices

**Run once** at **59a44bc850a87da9396803194c03bf2ec031298b**.

**Who wrote this.** Astra designed 155 and wrote the code. Astra's chat then ended, and the owner asked Claude Code to take over. Claude Code wrote this request, reviewed the code and runs it, so no second party checked the request itself. The design, code, seeds and pass rules are Astra's and unchanged. [Design and review](../desk/155.md) · [Code review](../desk/claude.md#answers) · [Player](../binary/CHESS-JOINT.md)

## Protocol

- Freeze the 154 seed 22 player, round 304, digest below. It supplies the search and every continuation.
- One 900-second collection run, 13 threads, depth two, fork choices at depth four, seed **15522**. Smoke seed 19055 is disposable. No human or Stockfish data in training.
- Four arms: full, single, immediate and base. Stockfish 19, 50 ms, one thread, 16 MiB hash, no tablebases. Our depth is four plus captures. The 154 openings, both colors, 128 games per setting. Every arm plays the five rated settings and full also plays skills 0, 3 and 5. 2,944 games, eight at once.
- Report separately: supported products, prediction on the untouched forks, changed choices among 256 first decisions, rated points, and both paired spreads.
- **Strength counts as yes** only if full is strictly ahead of base, single and immediate. **A lead counts as shown** only at twice both spreads. A tie or loss is reported as such.
- No tuning, no second run, no choosing by score. One training run and reused openings. No human rating.

## Predictions, written before the run

- Several products will pass confirmation. With so many tried, some of them will be chance.
- The gain on untouched forks will be small. The size could go either way.
- Full will change many choices. I do not expect a shown lead over single, and I am unsure whether it beats base. The base search already picks its move for a reason, and the new facts are shallow.

## Command

Use a clean checkout at the pinned revision. Set STOCKFISH and BASE_MODEL to the confirmed local files. No downloads, packages or GPU. Estimate 40–100 minutes, under 4 GiB RAM and 2 GiB of local disk. Hard limits: 16 GiB RAM, 20 GB local, four hours.

~~~sh
export STOCKFISH BASE_MODEL
timeout --kill-after=15s 14370s bash -euo pipefail <<'RUN'
revision=59a44bc850a87da9396803194c03bf2ec031298b
model=520896bb1c6043a25ed2da34d6ca2b064e5f47135e27adb14e836df457412af7
test "$(git rev-parse HEAD)" = "$revision"
test -x "$STOCKFISH"
test "$(sha256sum "$STOCKFISH" | cut -c1-8)" = 0f83d24c
test "$(sha256sum "$BASE_MODEL" | cut -d' ' -f1)" = "$model"
test ! -e runs/155-check
test ! -e runs/155
mkdir -p runs/155-check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O2 -pthread binary/test_chess_joint.cpp -o runs/155-check/tests
runs/155-check/tests runs/155-check
g++ -std=c++17 -O3 -march=native -pthread binary/chess_joint.cpp -o runs/155-check/player
g++ -std=c++17 -O3 -march=native -pthread binary/chess_repair.cpp -o runs/155-check/old
node binary/test_chess_joint_match.js
node binary/test_chess_joint_audit.js
python3 -B binary/test_chess_joint_run.py
python3 -B binary/chess_joint_run.py --exe runs/155-check/player \
  --base-model "$BASE_MODEL" --stockfish "$STOCKFISH" \
  --out runs/155 --revision "$revision"
node binary/chess_joint_audit.js runs/155-check/player runs/155 \
  runs/155-check/old "$BASE_MODEL"
RUN
~~~

## Return

- An external interruption during matches may continue with `--resume` inside the original budget. Any failed test, check or limit stops the run and is reported. No retry or substitution.
- Under `results/155-chess-joint/`: `report.md`, `summary.json`, `impact.json` and `games.json.gz`, below 1 MiB together. Learned values, logs and raw match files stay local. No follow-on run.
