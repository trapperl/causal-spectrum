# Using the two neural JEPAs

[Design and reviews](../../../desk/173.md) · [Paired trainer](paired.py) · [Clip interface](query.py)

Both models take the same two seconds of images and audio and predict image, sound and caption representations. The image and sound forecasts can also condition on an available caption. The caption forecast sees audiovisual history alone. There is no raw byte reconstruction loss.

**Reference** uses a shared audiovisual GRU, convolutional sensor encoders and multiplicative gates. AdamW trains the online encoder and predictor. An exponential moving average supplies the stop-gradient targets. **Enhanced** starts from the same parameters and adds the shared-context loss, learned response classes and predictive memory. It sees the same windows. The optimizer states, target encoders and learned memory survive together in each saved generation.

## Large paired JEPA (175)

[Design and review](../../../desk/175.md) · [Architecture](net175.py) · [Training](train175.py) · [Resource measurements](profile175.py) · [Private query](query175.py)

The new pair starts with 51,942,112 trainable parameters per model and a frozen 8,804,256-parameter EMA copy in each. The enhanced arm also uses the measurement anchor and the five mathematical learning signals. The input format changes, so keep previous generations separate. A new architecture needs its own request and owner approval. No previous run is resumed by this guide.

**Input contract.** Provide a private UTF-8 JSONL manifest under `runs/` with one approved source per line. Required fields are a unique `id`, a relative `file` under the manifest directory, and `split` equal to `train` or `dev`. Order training rows first. Optional `caption` is eligible free text only. Omit it when unavailable. Optional `start` and `ticks` select a permitted range in eighths of a second, default 0 and 80, maximum 480 ticks. Each clip needs aligned video and audio, with at least 55 complete training ticks or 48 development ticks. The reader streams local files using existing FFmpeg. No URL, class label or hidden answer is an input. For earlier data, keep the same approved split and text exclusions. This code does not select or authorize a dataset.

For the approved local AVCaps run, [avcaps175.py](avcaps175.py) reconstructs the manifest from the original 173 prefix and a locally verified JSONL map of 1,600 matching `id` and `file` entries in that order. With `--archive`, `file` is the exact member name in the original training ZIP. Pass the same `--archive` to the manifest builder, verification, trainer and query. Only the approved member for a requested recording is inflated into a bounded anonymous memory file. FFmpeg seeks within that file. The archive is counted once and remains intact. Bind the complete 173 cursor via `--parent`. Keep both metadata files private. Only the existing 1,200 training sources and 400 development sources are eligible. No tail, validation set, test, category labels or external data.

If media and the original run live in sibling directories of the checkout, pass `--project-root "$PROJECT_ROOT"` alongside `--archive` to all four commands. Use the absolute common project directory containing the checkout, tape, index, captions, mapping, archive and 173 output. Only the explicitly named inputs can use this wider root. Keep the new manifest, library and outputs under this checkout's `runs/`. Use original paths without links or copies so the recorded file identities stay intact. Omit the project option when all inputs are in the checkout.

Use at least 1,200 distinct training recordings and a separate development set. One round comprises 1,200 distinct sources. A seeded permutation assigns each source to one slot with a fixed confirmation fold. Each slot cycles over its assigned records. With an uneven count some slots repeat sooner. After 512 calibration steps, each round contains 115,200 window predictions per arm, packed in matched batches of 8, 16 or 32. The training command pins one size. Score at most the first 400 development recordings without augmentation. The training objective also contains spread penalties, so its absolute value differs from monitoring cosine loss.

Each round records actual read counts for new compounds, how many previous additions received an optimizer step and how many moved away from zero, noise decisions and the two models' curves. Growth and scoring precede the next empty census. The empty payload is represented by an explicit null and retains its length and digest checks. Every checkpoint is read with `weights_only=True`. The verified snapshot contains both models, anchors, optimizer states, learned directions, evidence and a deterministic sampler cursor. Keep the associated manifest, recordings and noise library unchanged. An intentional pause can be continued at the same pin and configuration. No automatic retries.

**Resource limits.** For 175 only the [locally confirmed limits](https://github.com/trapperl/causal-spectrum/commit/8b3d22f9390d8c265259640307ca59c1bb329fa0) are 22 GB of project files, 20 GiB GPU, 16 GiB host and 36 GiB combined. Reserve room for the driver and decoding by capping the allocator at 18 GiB and worker RSS at 12 GiB. Charge the full 20 GiB for the device when telemetry is missing. The previous jobs keep their original limits. A synthetic sizing invocation exercises one batch size and counts serialized model bytes without saving synthetic weights. Treat projections separately from peak measurements. Real training requires two 1,536 MiB slots and 128 MiB reserve inside the total file budget. The first calibrated save, first training group, subsequent timed saves and each round boundary are verified before rotation.

**[176](../../../desk/176.md) after the 175 stop.** The decoder keeps only complete synchronized ticks inside the requested window. Extra resampled audio is discarded, and too little audio still stops decoding. Scan all 1,600 approved rows with the corrected decoder before training. Preserve the stopped checkpoint and use a separate `runs/176-paired` directory. The default file limit stays at 22 GB. Only an explicit `--disk-gb 23` for that output with local owner approval allows 23 GB. The chosen ceiling must also match on continuation after an intentional pause. No automatic retries.

**Private forecasts.** Use a verified inactive 175 generation, its noise library, original manifest and a local two-second clip. Choose either `reference` or `enhanced`. The output directory must be new.

```bash
"$PYTHON" -B binary/world/neural/query175.py \
  --run "$RUN" --noise "$NOISE" --manifest "$MANIFEST" --archive "$ARCHIVE" \
  --project-root "$PROJECT_ROOT" --arm enhanced \
  --clip "$CLIP" --horizon 8 --out "$PWD/runs/175-forecast"
```

The forecast contains three 128-dimensional vectors. The caption row is marked unavailable and zeroed when the arm saw no caption targets. Optional `--retrieve` searches only the most recent complete training round. Its preview and caption are retrieved training examples. Do not publish them.

## Continue and query 174

[174](../../../desk/174.md) keeps both 173 models and resumes from the **completed** pass count. Use [continue174.py](continue174.py) only with the reviewed 174 request. It requires the separate, inactive 173 parent and original compiled noise library. The guard verifies the parent again before every child commit. A 174 pause keeps the partial source census and error tensors with both networks. Never pass a 174 checkpoint to the original paired trainer.

Each new pass samples the training prefix again. [Refresh](refresh.py) replaces the previous source census. [Discovery](regrow.py) tests blocks built from the probes and surviving roles on two disjoint training panels. A supported distinction that separates prediction errors can earn a [trainable predictor vector](growing.py). New vectors contribute zero at insertion. Backpropagation trains them on subsequent windows. Contradicted identities lose their vectors and optimizer moments. The 400 monitoring recordings are development data.

For either generation use the query below from the 174 checkout. Point `RUN` at the selected paired directory and `NOISE` at the original 173 library. It restores the correct network including any learned expansion.

## Ask a model about a clip

Run locally in the pinned checkout. Use the existing project Python. Set `RUN` to the verified paired output directory, `NOISE` to the same compiled `noise.so`, and `DENSE`, `INDEX`, `CAPTIONS` to the same training sources as the job. Keep those values private. Set `CLIP` to a local file with images and sound readable by the installed FFmpeg, or a folder containing `clip.rgb` and `clip.pcm`. Use a fresh private output folder under `runs/`.

```bash
umask 077
"$PYTHON" -B binary/world/neural/query.py \
  --run "$RUN" --noise "$NOISE" --arm enhanced \
  --tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS" \
  --clip "$CLIP" --start 0 --horizon 8 --out "$PWD/runs/173-query-1"
```

For the other model change `--arm` to `reference` and choose a new output folder. The query uses CPU and requires an inactive verified generation. It cannot open a training worker's live checkpoint. A raw packet is a 32×32 image of interleaved RGB bytes and 1,000 mono signed 16-bit little-endian audio samples at 8 kHz. Both start and delay are in eighths of a second. Only the 16 packets from the selected start are given to the predictor. A delay of 1, 4, 8 or 16 is measured from the last of those observations.

| Private file | Meaning |
|---|---|
| `prediction.npy` | Three real model outputs in image, sound, text order, 128 values each |
| `image.ppm`, `frames.ppm`, `sound.wav` | First frame and one-second preview of the closest training continuation in a gallery with one candidate per training recording |
| `caption.txt` | Training caption with highest similarity to the independent caption forecast |
| `summary.json` | Cosine scores, gallery size, delay and model identity |

These examples are retrieved, so the caption may come from a different recording than the preview. No generator reconstructs pixels or writes new prose. The gallery never uses evaluation candidates.

## Where the mathematics acts

- [objective.py](objective.py) aligns the centered neural Gram matrix with the symmetric form of the owner's shared-context walk on observed target responses. The other terms penalize disagreement within a supported substitution, insufficient separation on a counterexample, loss of delayed response information and failure to predict the learned block readouts. A term without evidence contributes nothing. On first measurable support its gradient on the online sensor encoders is scaled to one quarter of the base gradient norm. Coefficients then stay fixed.
- [roles.py](roles.py) searches joint factors even without individual gains, shrinks counterexamples into products, and validates candidates on later recordings. Accepted class membership becomes an input to further discovery. A contradiction can withdraw dependent roles. Pulling readouts backward through the two possible next bits is the finite analogue of R136. Its guarantee covers the declared block readouts.
- [memory.py](memory.py) stores joint responses, applies the two factors of the walk, and feeds predictions from previous evidence into the neural predictor. Stable probes are calibrated from a copy at recording 128. The real EMA and online encoders continue training. The 16-tick history and discrete tests are bounded. Eight-bit questions about target features are separate from the full continuous representations.
- [noise.cpp](noise.cpp) reuses the integer shared-context spectrum and the 1/2/4/8 independent-source protocol. The calibration includes disjoint reference observations and can abstain. Source-order checks prevent extra passes from posing as new evidence. Ordered history disagreements change the weight given to uncertain observations. This passive tape cannot establish causal effects of interventions.

## Train and retain

Only use the separately approved local run command. The [paired schedule](paired.py) keeps equal update counts through every checkpoint. After the first pass, new window draws train all online layers against the updated EMA while the discrete bank stays fixed. This prevents duplicate sources from manufacturing independent confirmations. The original fixed-pass schedule in [train.py](train.py) is available for review. Do not run both schedules as separate jobs.

The persistent cursor is `current.json`. A checkpoint includes both networks, AdamW states, target and measurement copies, graph, noise evidence and sampler position. Data order and window draws are derived deterministically from the seed and cursor. Only an intentional pause permits `--continue` with the original inputs and no pause limit. A separately authorized continuation of a completed pair uses `--parent` with a new output directory at the same pin. A failed job does not automatically retry. Earlier models and input files stay unchanged.

The CPU fixture command in a fresh project-local output directory is

```bash
make -C binary/world/neural OUT="$PWD/runs/173-check" PYTHON="$PYTHON" check
```

No labels, network or GPU are required for the fixtures. Real training needs the owner's local GPU approval. Report mean future cosine loss and within-recording matching against each model's own persistence prediction. Target geometries can differ. Matching is the same observable decision for both models.

## 183 · Predict change in common observable units

[Design and review](../../../desk/183.md) · [Fresh worker](train183.py) · [Observable predictions](signal183.py) · [Scores](metrics183.py) · [Schedule and census](protocol183.py)

Both models predict a two-second history's future at delays of 1, 4, 8 and 16 ticks. The AV input contains neither a whole-record caption nor its presence flag. Eligible text remains a target. The two extra heads predict changes from the final tick in a fixed space, with an initial output exactly equal to carry. The five enhanced objectives, graph and role-channel corrections act before these heads. Each arm starts with 51,971,008 learned parameters. The enhanced arm can add up to 9,216 vectors. The earlier workers retain their original limit.

The fixed development comparison at one second uses two windows per recording. Report `observable` separately from the latent diagnostics. Only 400 development recordings at 32,912 paired updates produce a decision. A time stop or an earlier round is descriptive. The schedule tapers AdamW from 0.0003 to 0.00003 over nine rounds. A distinct checkpoint format and private directory protect the prior pair. No continuation option is provided for 183.

For CPU review on synthetic inputs use the existing `make check` target with a fresh private output directory. `make core-check` covers the non-Torch checks. Real training needs the separate reviewed request and local approvals.

For a private query after a verified run, follow the 175 query procedure with the 183 artifacts and add `--model 183`. In addition to the three embeddings, it writes a direct RGB tile prediction in `forecast.ppm` and 32 predicted band powers in `forecast_db.npy`. The latter cover (0, 250] Hz through (7750, 8000] Hz, in dB relative to unit mean square, floored at −90. Optional retrieval remains a separate preview of a training example. Keep all outputs private.
