# CSJEPA1 · Predicting shared representations

Linux, C++17 and the Python standard library. This is an integer, gradient-free implementation of the joint embedding predictive idea in the [world executable](../README.md). There is one learned coordinate system for text, images and sound. The target encoder is the same frozen mapping used for the input. There is no neural teacher. See [172](../../../desk/172.md) for the comparison.

## What a forecast means

For an image or sound forecast, give the model two observations one second apart and an optional caption. It predicts 32 feature probabilities for a packet one second after the last observation. For text it predicts the recording's caption features given the observations alone. This is caption matching, with no claim of language generation.

1. **Fit the representation.** The incidence rows are single bytes and adjacent bytes at each physical phase. Columns collect synchronized observations from the same training recording. Scale each present sensor to approximately equal mass. Apply two rounds of the two factors of the shared-context walk to signed integer probes, centering and orthogonalizing at the recording step. Proportional incidence rows yield identical projected responses. Aggregate known responses and split at learned per-sensor thresholds. A 32-bit collision alone cannot establish contextual equivalence.
2. **Predict.** From the visible codes, select individual coordinates and joint blocks, then look for further splits inside them. Count target-bit outcomes. Pool leaves with matching empirical response rates under the same parent while preserving their separate counts. Later evidence can separate them again. A proposed predictor earns influence from its forward squared-probability improvement over the running marginal, averaged by recording. The last open evidence group is carried across saves.
3. **Read bytes if needed.** Training also counts bytes by component phase and observed feature value. A query mixes these conditional distributions using the feature forecast. This answers how likely each byte value is in that phase of the packet. It cannot locate each pixel, waveform sample or letter. Byte readout parameters and errors have no path into feature learning.

## Commands

From the repository root, run `make -C binary/world jepa-check` for the executable and synthetic checks. Substitute the executable's path for `world`.

```sh
world jepa fit OUT PACKETS
world jepa resume IN OUT PACKETS
world jepa info MODEL
world jepa forecast MODEL T|I|S PROMPT
world jepa bytes MODEL T|I|S PHASE PROMPT
world jepa compare MODEL PACKETS [REFERENCE]
```

Choose one of T, I and S. Files containing packets can be replaced by `-` for standard input. A record contains ASCII B, a little-endian uint32 caption length (0–512), caption bytes, a little-endian uint32 frame count, the frames, then ASCII E. Each frame holds 3,072 RGB bytes in 32×32 row order followed by 2,000 little-endian mono PCM bytes (1,000 signed 16-bit samples at 8 kHz). A frame lasts ⅛ second. No byte pairs cross packet boundaries. A prompt is exactly one record with at least nine frames. Only the last frame and the frame eight steps earlier are visible. Text queries discard the caption.

- `fit` writes a new model after 2–512 complete records. `resume` keeps the encoder fixed and updates predictors and the readout on each new record. Outputs must be fresh paths. The format is distinct from CSWORLD8. `info` verifies and reloads the state.
- `forecast` reports the mass for bit one in units of 1/65,536. `bytes` reports all 256 masses summing to 2²⁴. Use phase 0 for text, 0–2 for RGB and 0–1 for low and high PCM bytes.
- `compare` accepts up to 200 adjacent pairs. Reference scoring requires a closed revision 1 CSWORLD8 checkpoint with the same training cursor. The operator must verify its exact provenance. All models stay frozen. Summary frequencies are in parts per million. Log costs are in units of 1/65,536 bit per feature or byte. Compare like units. The feature summary includes all coordinates and separately the subset varying in the evaluation targets.
- `run.py` is the private training coordinator for 172. It verifies chunk boundaries, save and reload, file identity and resource limits. It rotates its own derivatives after validation. An intentional pause is resumable with the same inputs and pin. A failed run never restarts automatically.

The main result is within-recording assignment of future packets against carrying the last representation forward. Cross-recording assignment can benefit from recognizing the scene. The frozen byte reference scores candidates sequentially and uses rescaled image histories for assignment. Its raw byte cost uses the original 32×32 packets for identical byte targets. The two systems have different training schedules, sampling and output capabilities.
