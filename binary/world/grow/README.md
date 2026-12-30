# Train and use one byte model

`world grow` is the Linux C++17 implementation of [169](../../../desk/169.md). Train, continue, inspect and generate from **one private CSWORLD8 file**. The model starts empty. The repo contains no trained state. No packages beyond the standard C++ and Python libraries are needed. CPU only. The examples describe the interface for local use. They do not start a job.

## Build from the repository root

```sh
make -C binary/world grow-check
W=runs/world/world
A=binary/world/grow/stream.py
"$W" grow help
```

`make -C binary/world check` also exercises the earlier models. CSWORLD8 revision 1 has its own training state. There is no implicit import of a CSWORLD1–7 model or of the AVCaps pilot.

## One source, many senses

Use a private working directory for all inputs and outputs. A source is one independent recording or document. Order its observations as available. The examples use shell variables for local files. Use distinct sources for the first and second updates.

```bash
set -euo pipefail
umask 077
python3 "$A" pack --text-file "$TEXT" --image "$RGB" --sound "$WAV" |
  "$W" grow train "$FIRST" -
python3 "$A" pack --sound "$NEXT_WAV" --image "$NEXT_RGB" --text-file "$NEXT_TEXT" |
  "$W" grow resume "$FIRST" "$SECOND" -
"$W" grow info "$SECOND"
```

`pack` accepts repeatable options in observation order. Use `--text` for a literal UTF-8 string, `--text-file` for verbatim text bytes, `--image` for binary P6 RGB8 PPM, `--sound` for uncompressed signed 16-bit PCM WAV and `--raw` for any byte stream. File arguments can be `-` for stdin. Headers are removed on the image and sound paths. Concatenate packed sources to train many in a process. The `av` adapter reads only the prepared training tape. Its range is half open. Do not replay a source as new noise evidence. The caller must group duplicates before packing. No identity goes to the model.

A default pack starts and ends a source. Use `--open` on its first piece and `--continue` on the next to split a long source across saves. Physical EOF between records **does not** end it. The checkpoint contains the live histories, registers, partial discovery, trials and noise panels. A new source clears the histories and registers, keeping learning. Always use a fresh output name. Keep the previous file until the producer and learner both exit successfully and the new file loads. A failed upstream command between records can leave a valid short prefix. Discard that output. Never commit packets, checkpoints, local output or generated samples.

## Predict, generate and inspect

```bash
python3 "$A" pack --open --image "$RGB" --sound "$WAV" |
  "$W" grow next "$SECOND" T -
python3 "$A" pack --open --text 'The sound of ' |
  "$W" grow generate "$SECOND" T 80 17 -
python3 "$A" pack --open --text 'A scene' |
  "$W" grow generate "$SECOND" I 6912 17 - |
  python3 "$A" ppm 48 48 > "$OUT_PPM"
python3 "$A" pack --open --image "$RGB" |
  "$W" grow generate "$SECOND" S 16000 17 - |
  python3 "$A" wav 8000 1 8000 > "$OUT_WAV"
```

- `next` prints all 256 positive integer masses summing to 16,777,216 and matching maps. `R T I S` select the next physical byte to query. Omit the optional prompt argument to continue the saved state. Pass a filename or `-` for an open prompt. A new prompt starts with a clean history unless packed with `--continue`.
- `generate MODEL TYPE COUNT SEED [PROMPT]` writes exactly COUNT raw bytes to stdout. Prompting and drawing advance a temporary copy of the live state. They never train. Nothing guarantees UTF-8, recognizable pictures or meaningful sound. Inspect output safely before playback.
- `score MODEL [PACKETS|-]` prints frozen prediction cost for each channel alongside the same raw path without the learned maps. Mean bits per byte are in Q16, so divide by 65,536. Lower costs are better. Zero observations means no score. This counts all supplied payload bytes, including any prefix bytes.
- `info MODEL` reports cumulative **before-update** training costs, active maps, noise status, budget charges, refusals and process peak. The cutoff field is zero until calibrated. A map read or dependency is a route through the graph, not proof of a useful contribution.
- `rule MODEL ID` prints the local spellings, pooled class IDs and discovery counts of one map. IDs start at zero. `T3/0` reads the third most recent text byte. `@3/0` reads the previous firing register of definition 3. Suffixes 1–8 take a bit, 9–15 shift right by 1–7. A class is meaningful only inside its definition. This diagnostic can reveal training data. Keep it private.

## Wire and resource contract

`B` begins a source, closing any open one. `E` closes an open source. Each payload record is one tag, little-endian uint32 stride, little-endian uint32 length, then exactly that many literal bytes. Use stride 1 for R/T, RGB bytes per row for I and bytes per PCM frame for S. Use positive lengths divisible by stride. Packet boundaries and sizes are invisible to the predictor. Stride can suggest a lag for a future map. A header, filename or end marker never becomes a prediction target.

The learner lowers its address-space ceiling to at most 10 GiB. Snapshots are privately created without overwrite and have a separate 8 GiB file limit. Loading verifies length and checksum. Reserve space for both old and new snapshots plus all other job files before using it. The model command does not enforce the aggregate job limits, schedule automatic checkpoints or manage input offsets. Those belong to the local runner. See [compute constraints](../../../COMPUTE.md).
