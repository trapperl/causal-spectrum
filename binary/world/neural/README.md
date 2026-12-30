# Using the two neural JEPAs

[Design and reviews](../../../desk/173.md) · [Paired trainer](paired.py) · [Clip interface](query.py)

Both models take the same two seconds of images and audio and predict image, sound and caption representations. The image and sound forecasts can also condition on an available caption. The caption forecast sees audiovisual history alone. There is no raw byte reconstruction loss.

**Reference** uses a shared audiovisual GRU, convolutional sensor encoders and multiplicative gates. AdamW trains the online encoder and predictor. An exponential moving average supplies the stop-gradient targets. **Enhanced** starts from the same parameters and adds the shared-context loss, learned response classes and predictive memory. It sees the same windows. The optimizer states, target encoders and learned memory survive together in each saved generation.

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
