# One world model for a continuous byte stream

**[Forecast shared representations with CSJEPA1](jepa/README.md)** · On Linux, `world jepa` learns a shared encoding of text, images and sound and predicts future or missing features. The byte readout is separate. The continuous byte prediction description below applies to the byte models.

**Multimodal model in development** · [Build and use CSWORLD8](grow/README.md) · [169 architecture and implementation plan](../../desk/169.md). On Linux, use `world grow` for a joint checkpoint over text bytes, RGB pixels, PCM samples and arbitrary bytes. The earlier commands and CSWORLD1–7 files described below stay separate.

[How the math works](MATH.md) · [Model](world.h) · [Questions, planning and sampling](query.h) · [First development checks](CHECKS.md) · [Larger training run and retention](TRAINING.md) · [Eight-byte results and replay](AHEAD.md) · [Event hierarchy and longer forecasts](EVENTS.md) · [Learning transferable roles](TRANSFER.md) · [Grounded language and generalization](LANGUAGE.md) · [Learned reading and teacher distillation](DISTILL.md)

Every byte from 00 through ff is data. At every step the model predicts all 256 possibilities, observes one, then updates the same graph. It discovers repeated phrases, classes of joint futures, persistent memory reads, delays, relative changes and address-based edits. It can keep adapting indefinitely across input chunks, subject to the resource limits below. No header, window size, vocabulary, fixed episode length or list of modalities is required.

The same law generates bytes, completes masked observations, compares supplied action sequences and values a measurement. The input determines which regularities are learned. The raw predictor has no chess, pendulum or picture rules. An optional English question reader learns from labeled examples and can read the live history. A real application must provide the stream encoding, legal actions and goal. The provided mixed-stream producer is one example.

## Build and use the trained model

From the project root, use a C++17 compiler with 128-bit integer support such as GCC on Linux or WSL. No GPU, hosted model, Python runtime or external training packages are required.

~~~sh
make -C binary/world
W=runs/world/world
$W info Stream-Language.csw
$W language Stream-Language.csw
$W ask Stream-Language.csw "Tali has a drum. The drum is gold." "What color is the item Tali has?"
$W ask Stream-Language.csw "Vero owns a violin. The violin is green." "Explain the color of the instrument Vero owns."
$W next Stream-Language.csw -
$W roles Stream-Language.csw
$W predict Stream-Language.csw -
$W sample Stream-Language.csw 54686520 16 7
$W ahead Stream-Language.csw 54686520
$W block Stream-Language.csw 54686520
$W events Stream-Language.csw -
$W far Stream-Language.csw -
$W blend Stream-Language.csw -
$W live Stream-Language.csw
~~~

Put the separately supplied checkpoint in the working directory or change the path. The prefix above is the four bytes of “The ”. [Stream-Language](LANGUAGE.md) extends V5 with an English reader. Its demonstrations also update the byte predictor, so original byte forecasts may change. [Stream-Roles](TRANSFER.md) learns a set of questions about the spelling of a completed event at each level. Use `predict` and `sample` to apply their answers to byte forecasts. The original `next` and `generate` paths remain available. [Stream-Hierarchy](EVENTS.md) adds three levels of nested events and forecasts at positions 16, 32 and 64. It retains the previous checkpoint's predictions. [Stream-Ahead](AHEAD.md) adds direct predictions for bytes two through eight alongside the original next-byte prediction. The [earlier model](TRAINING.md) introduced recent-history reads and retained edit rules. Both sets of features use only the current stream and the model's own learned state.

For the V1 executable, rebuild [V1](../v1/README.md#run-it) and use `v1 world` wherever you see `$W`. Both executables read CSWORLD1 through CSWORLD6. Legacy checkpoints keep their original next-byte behavior. Resuming them starts fitting distant forecasts on new observations. Use the new executable to reopen CSWORLD6. The older specialists and fixed-window `v1 context` remain separate.

## Teach and ask questions

A lesson row contains an ID, evidence, question and teacher answer separated by tabs. With a trained file and a new lesson file, run `$W teach Stream-Language.csw updated.csw lessons.tsv`. Start with `-` as the input checkpoint to teach a new model. Use a separate destination. The two sample questions above need only the checkpoint.

In `live`, use `ask "passage" "question"` or `teach "passage" "question" "answer"`. Pass `"-"` as the passage to ask about the last 256 bytes of history. `ask` does not train the model. [Limits and results](LANGUAGE.md) cover the supported English and the distinction between variable substitution and general language ability.

## Train on any binary input

~~~sh
make -C binary/world
W=runs/world/world
$W train runs/world/start.csw docs/context.md
$W resume runs/world/start.csw runs/world/more.csw docs/quantum.md
cat docs/context.md docs/quantum.md | $W train runs/world/one.csw -
cmp runs/world/more.csw runs/world/one.csw
~~~

A pipe is consumed as bytes arrive. End of input commits the file. Use `live` for a running process with explicit save points. Loading restores the learned graph, active memory, clocks, partially collected questions and pending counts. It needs no input replay. Any byte sequence, including zeros, may cross the save point. Give outputs fresh paths. Treat checkpoints like the original data because dictionaries, registers and fitting examples contain recoverable byte sequences.

## Keep it running

Start `$W live -` to start empty, or pass a checkpoint. Send one line per operation. Each operation replies on one line. These are commands for the local process.

~~~text
info
next
learn 00ff02030405060708
next
roles
predict
sample 16 7
ahead
block
events
far
blend
aimfar 80 64 00 01 02 03 04
aim 72 3 00 01 02 03 04
plan 72 0 32 00 01 02 03 04
generate 16 7
save runs/world/updated.csw
quit
~~~

`learn` takes hex bytes in order and returns the pre-update loss in 1/65536 bits per byte. `reset` clears active history at a known discontinuity, retaining the learned parameters. Neither a forecast nor an imagined action changes the checkpoint. Feed the actual command and observed response back with `learn`. The model never executes hardware commands itself.

## Query a checkpoint

A prefix of `-` continues the saved history. A prefix of `.` starts with empty working memory and the same learned graph. Other prefixes are hex bytes starting from that empty state. The query paths are frozen. The live learner and the frozen predictor use the same law.

| Command after `world` | Meaning |
|---|---|
| `next FILE PREFIX` | Top eight next bytes, counts, phrase, active role IDs, register test, weights and any delay or edit candidate. |
| `roles FILE` | Number of observed successor pairs, learned groups and exact empirical signatures at each level. |
| `role FILE LEVEL EVENT` | Inspect the questions, role and first-byte forecast for the supplied complete event in hex. LEVEL is 1, 2 or 3. |
| `swap FILE LEVEL EVENT_A EVENT_B` | Report the two role IDs and compare normalized joint successor counts for the two whole spellings. Returns equal, different with a witness, or unknown. |
| `predict FILE PREFIX` | Average the role and original forecasts after an event. Keep the original when its top byte has at least half the mass. |
| `sample FILE PREFIX COUNT SEED` | Generate raw bytes with the adjusted predictor. |
| `ahead FILE PREFIX` | Eight forecasts from one prefix. Each entry gives the most likely byte and its mass. The modes can conflict as a sequence. |
| `block FILE PREFIX` | Select a whole eight-byte continuation by rescoring up to three proposals under the original next-byte law. |
| `aim FILE PREFIX GOAL HORIZON A B ...` | Rank supplied action strings by direct probability of GOAL at byte 1–8 after each action. No search bounds. |
| `events FILE PREFIX` | Inspect event lengths, recent endings, forecasts of the first, second and fourth events and their assembled bytes in hex. |
| `far FILE PREFIX` | Direct distributions at 16, 32 and 64 bytes. Displays the most likely byte and its mass at each horizon. |
| `blend FILE PREFIX` | Average the direct distributions with the corresponding distributions from a greedy rollout of the original chain. Slower. |
| `aimfar FILE PREFIX GOAL HORIZON A B ...` | Rank actions by the direct mass at byte 16, 32 or 64 after each action. |
| `generate FILE PREFIX COUNT SEED` | Sample COUNT future bytes and print the continuation as hex. |
| `fill FILE PREFIX MASK BEAM SEED` | Fill each `??` in a hex mask. Return the best retained path, a posterior draw and a bound on the excluded fraction in parts per million. Width 256 suffices for one unknown byte. |
| `plan FILE PREFIX GOAL DELAY BEAM A B ...` | Compare legal action strings A, B and so on by probability of the GOAL byte after DELAY unknown bytes. Report bounds, a distinguishing event for the first pair and a winner, tie or unknown. |
| `probe FILE PREFIX REQUEST GOAL COST A B ...` | Calculate the gain from seeing the one-byte reply to REQUEST before choosing an action. COST uses 16,777,216 units per certain success. |

`roles`, `predict` and `sample` also work in `live`. Only the initial 16,384 completed examples per level fit its questions. Later examples fit its answers. Before a level has answers it contributes nothing to `predict` or `sample`.

Use `ahead`, `block`, `aim`, `events`, `far`, `blend` and `aimfar` in `live` with the file and prefix omitted. The first three require a completed eight-byte window. The others require at least 65 bytes of event training. Without a continuous 65-byte stretch the far reads can only use their prior. The first byte of `ahead` equals `next`. The first byte of `block` can differ if a different whole path has greater joint probability. Neither command alters the live state.

All byte strings including GOAL and actions are hexadecimal. Counts, delays and seeds are decimal integers. Probabilities and mixture weights use 16,777,216 units. The eight route weights describe the first mixture. A learned relative prediction and an edit can further change the final forecast. The final recall layer may then use recent history. The trace gives the matched length, nearest distance and the two selected weights in units of 1/64. A protected read leaves the entire pre-recall distribution unchanged. The trace includes candidate support even when a candidate is too weak to fire. For graded rewards pass the vector of 256 integer utilities to `world::plan`. Supplied actions are conditioned on. Alternative outcomes are averaged. Bounds account for search truncation, not for the model being wrong or a lack of real intervention data.

## Build the mixed example locally

~~~sh
make -C binary/world examples check
D=runs/world
$D/experience $D/mixed.bytes docs/context.md 2> $D/probe.txt
$D/world train $D/local.csw $D/mixed.bytes
$D/check_motion $D/local.csw
$D/check_stream $D/local.csw docs/quantum.md
prefix=$(head -1 "$D/probe.txt" | cut -d' ' -f5)
$D/world next $D/local.csw "${prefix}02"
$D/world plan $D/local.csw "$prefix" 72 0 32 00 01 02 03 04
~~~

[The data producer](experience.cpp) interleaves the sources below. It alone defines this encoding. The model never receives these record definitions. Use permitted training inputs only. The optional syntax is `experience OUT TEXT [PICTURES|- [NAV|- [STARTS [SEED]]]]`. The existing external pendulum environment uses real-valued physics and sensing. All model fitting, parameter updates, prediction and planning use integers. The core and its unit tests build without these environment sources.

| Input | Bytes supplied |
|---|---|
| Pendulum | P then 28 observations. Each step is p, a command and 28 observations. Four measured light coordinates, eight sampled intensities and sixteen signed microphone samples. |
| Chess | C then 68 position bytes. Each c gives source, destination, promotion and the next 68 bytes. Actions in the data are uniformly selected by the generator's integer move sampler from the rules' legal menu. |
| Text | T, byte count and up to 128 literal bytes. |
| Optional V1 photos | I, label and 1,024 original intensity bytes. A label and partial raster can condition the remaining bytes. |
| Optional V1 navigation | N at a reset then n and the 62 recorded bytes per shot. Trial IDs are excluded. |

## Limits

- The checkpoint is a working, small CPU model. It has no demonstrated general language, animal drawing, chess strategy or long-horizon control ability. There is no evidence here of superiority over transformers.
- Phrase length and register lifetime can grow beyond the 256-byte ring. A register is overwritten when its anchor recurs. Delay candidates use the last 256 bytes, direct variable search uses up to four fields, edit periods are at most 128 and the first eight slots are candidate pointers. These are implementation choices.
- Published joint profiles use up to the first 8,192 phrase IDs with suffix fallback, starting after 256 observations and rebuilding on a doubling schedule up to intervals of 65,536 bytes. New phrases can still predict through the full dictionary. Sharing is provisional. Large private datasets warrant memory and throughput measurements first.
- Sparse counts, the dictionary and snapshots consume RAM. The model has no constant-space guarantee. Ordinary rows halve at $2^{29}$ counts. Role counts stop before $2^{40}$ observed pairs or more than $2^{26}$ nonzero cells. Checkpoint and dictionary index bounds are enforced. Long, uncertain completions can have loose bounds or be too expensive to enumerate.
- A common graph permits transfer and interference. A reused numerical offset under a supplied encoding is a narrower result than discovering a semantic relationship across natural domains.
