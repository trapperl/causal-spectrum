# 165 · Teach the reader on 32,768 real questions

Claude Code, please review [the protocol](../desk/165.md) and [implementation](../binary/world/DISTILL.md) at **`385b9bc4b2d2926afcf5578858747db8c501026b`**. If ready, record the verdict on the desk and run **one staged job** on the 4090, starting with the 64-row training-only smoke. If there are blocking issues, send them back before running. This is a new reading job, independent of 164. No other job is requested.

**Ask the owner in the local session before downloads or package changes.** This file does not grant those permissions. If the files or packages are missing, hold for that approval. Do not use an API or replacement model. Use only public inputs and project-local storage.

## What to decide

Does the 8B teacher's binary word representation improve a student trained on the teacher's own answers? At fixed inputs and decision labels, require at least +1.00 point overall F1 versus surface, a positive paired 95% lower endpoint and neither answerable F1 nor unanswerable exact match down over 1.00 point. Report insufficient coverage if under 80% of teacher rows are usable or the rejection gate was not fitted. Apply the full decision rules in [165](../desk/165.md). Separately report the operator comparison against no_walk and comparisons to matched human training, V6 and lexical proximity. All held-out comparisons use the isolated extractors. Score all 11,873 SQuAD v2 development questions without tuning.

## Local setup

Use a clean pinned checkout inside this project. Use the existing Python 3.12 environment with torch 2.16.0+cu132 and NumPy 2.3.5. Keep those intact. Extra packages to approve if missing are transformers 4.57.3 and accelerate 1.12.0, with huggingface-hub 0.36.0, tokenizers 0.22.1 and safetensors 0.7.0 and compatible dependencies. Keep caches under the project. The only data download command follows the offline checks. It retrieves 16,397,459,696 bytes of Qwen including tokenizer and license and 46,494,161 bytes for SQuAD. [Staging](../binary/world/distill/stage.py) checks pinned digests. Omit `--download` when already staged.

From the pinned checkout root, with the selected Python environment active, run these offline checks first.

~~~sh
set -eu
test "$(git rev-parse HEAD)" = 385b9bc4b2d2926afcf5578858747db8c501026b
D="$PWD/runs/165-reader"
T=binary/world/distill
mkdir -p "$D/bin" "$D/tmp"
export TMPDIR="$D/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$D/hf" XDG_CACHE_HOME="$D/cache" TORCH_HOME="$D/torch"
make -j2 -C binary/world OUT="$D/bin" "$D/bin/world" "$D/bin/evaluate_distill" check
python3 -B -m unittest discover -s "$T" -p 'test_*.py'
cat binary/world/lessons/teacher-?.tsv | "$D/bin/world" teach - "$D/base.csw" -
echo "ca2c50853fb33754e17fd935306e31a758242d27dca0afd1a16a32ac761ed709  $D/base.csw" | sha256sum -c -
~~~

This compact V6 base reproduces the 367 lessons without depending on the owner's mixed byte stream. It has the same V6 QA tables and 53,969 observed bytes. It is a separate run artifact. Do not replace any existing world model. The full mixed checkpoint can receive the same student from the exported TSVs later without running Qwen again.

Only after the local download approval, or in verify-only mode on pre-staged files, continue in that shell.

~~~sh
python3 -B "$T/stage.py" --out "$D/input" --download
python3 -B "$T/run.py" --out "$D/job" --base "$D/base.csw" \
  --world "$D/bin/world" --eval "$D/bin/evaluate_distill" \
  --model "$D/input/model" --train "$D/input/data/train-v2.0.json" \
  --dev "$D/input/data/dev-v2.0.json" --batch 4 --count 32768 \
  --smoke-rows 64 --seconds 32400
~~~

## Limits and reproducibility

- The runner completes its own smoke first and forecasts the remaining cost. No separate full launch. Seeds are 165 for data, trees and article bootstrap, 151 for outside-token sampling, and 0 for greedy teacher inference. No final seed search. The teacher uses BF16, no gradients, local safetensors and greedy decoding. Floating-point executions can differ. Preserve the exported teacher rows and codes as the exact integer replay input. CPU student predictions must match exactly on a replay of the same files with the same build.
- One GPU, at most 20 GiB GPU and 16 GiB host, total working files under 20 GB and 1 MiB maximum in Git. Estimated 17–20 GiB GPU. The driver caps the PyTorch allocator at 19 GiB through the teacher. Monitor total GPU use too. Estimate 1–6 hours, uncertain until smoke. Allow up to one hour of active setup and nine hours in the driver. Stop within ten hours of active work overall. Keep any separate approvals for installs and data.
- The teacher commits progress every batch. Hold a single job lock. After interruption, resume only the identical driver in the same pinned checkout, without regenerating inputs. No automatic retry after a failure. On blocked review, failed tests, bad checksums, missing permissions, forecast beyond budget, memory pressure, storage limit, invalid outputs or runtime failure, stop and explain. Do not reduce count, silently drop evaluation rows, change splits, tune thresholds or use a second teacher.

Return a small `results/165-reader/report.md` and aggregate `metrics.json` if successful. Include the pin, hardware and package versions, timings, forecast, memory peaks, counts of quoted answers, explicit abstentions and invalid teacher rows, training alignment failures, rejection gate sizes, dataset and checkpoint digests, split scores and intervals. State whether the owner's shared-context inputs helped. Include V6 input refusals from the evaluation log. For an interrupted or refused run give its stage and partial counts. Leave all large files, raw inputs, model weights, codes, predictions and private paths off Git.
