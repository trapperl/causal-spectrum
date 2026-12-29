# 162 · Discovering exact swaps from a recording

[Protocol and review](../desk/162.md) · [Single-job driver](swap162_run.py)

The learner receives two switch vectors, their indicator readings and a mode per record. It sees the number of columns. It knows the four-flip recording policy, legal inputs, determinism and eight-pin limit. It never receives a graph, block width, number of parts, number of roles, perturbation type or expected answer.

## How the implementation uses the rule

[Discovery](swap162_learn.cpp) first proves which columns can affect each indicator. Nine disjoint remainders are a sufficient certificate. A guessed column cannot fill a missing proof. It then tests candidate masks against **every** incident indicator. A single observed contradiction settles a distinction. To merge two spellings it needs equality over all exterior settings and modes wherever their projections differ. A missing observation at one such comparison leaves it unresolved unless another entry separates the pair.

The learner compares four byte lanes together under validity masks. Comparing response symbols directly is equivalent to comparing all eight yes/no indicator questions. It searches nonempty local submasks in size order. An unresolved submask blocks a claim of minimality. A certified smaller part excludes all its supersets from the search. Any incomplete scope withholds the entire part list. This is conservative even for a seemingly distant part, because an unresolved indicator could use one of its pins.

[Verification](swap162_verify.cpp) works separately. It replays the certificate chronology, reprojects the delivered frames, enumerates masks in local integer order, propagates subset status through immediate children and compares individual symbols. It checks counts on every evaluated mask and all setting decisions and concrete separators on certified parts. For D it scores the very same answer against both compatible completions. For C it also checks injectivity across all four modes.

[Compilation](swap162_compile.cpp) creates a byte string. Its [reader](swap162_decode.cpp) can predict and replace spellings from that string alone. It checks the submitted routes against the true scopes, all local assignments across all modes and all spelling inverses. This enumerates every representative combination. It forces every B exception and counts agreements on unequal pairs. It tests 512 fresh scenes, all modes, simultaneous eligible replacements in A and B and inverse edits. D's missing cell must yield 255, the unknown marker. With no product cover the raw predictor is used, given complete supports. An incomplete support leaves no deployed model.

## Isolation and keys

The [driver](swap162_run.py) compiles three executables in a fresh private output directory. The [preflight](swap162_test.cpp) uses only fixed public literals, including deliberately corrupted submissions. It finishes before the pilot. Only the [referee](swap162_referee.cpp) links the [generator and oracle controls](swap162_generate.cpp) during evaluation. The [learner process](swap162_submit.cpp) links only discovery and compilation. Its working directory is empty. Each process gets one tape length and exactly those bytes on standard input. No future observations, files from prior views or result feedback enter discovery. The referee regenerates and compares the delivered tape, then reads sealed responses through the [pipe format](swap162_io.h). The two executables use the [same data types](swap162.h). This is auditable process separation on a trusted host, without an adversarial sandbox.

The pilot uses one world per size. Pilot seeds have bit 62 set and bit 63 clear. Scored seeds have bit 63 set. All lower bits come independently from the operating system. Each phase freezes all of its worlds, seeds and uniformly randomized view orders in a separate private manifest before evaluating that phase. Duplicate seeds are fatal. No pilot world, estimate of performance or learned state enters scoring. Require a complete pilot and total elapsed time plus 48 times the two-size pilot duration under 1,720 seconds before even drawing scored keys. This budgets 32 times the measured work plus 50 percent headroom.

Each manifest lists the streams in order. Each entry seeds its own `mt19937_64` directly. Within a world the four views replay the same wiring, role, table, recording and perturbation streams. D censors the B change at one uniformly selected isolated edge. Its alternate completion changes only that cell. The sixth stream permutes role assignments in the shuffled control. The seventh draws fresh full settings, rejecting either recorded frame and previous fresh settings. Views replay the same draws subject to their own exclusion sets. The four views are paired and every short recording is a literal byte prefix. The learner uses integers throughout, with no random search for parts or gradient updates.

## Reading the output

Only the scored section decides the result. Each size, view and length contains counts summed over worlds. A field beginning with `max_` gives a maximum across those worlds. An absent event count is zero. Missing sections in a stopped run are unavailable. The paired histogram uses A through D in that order, replacing failed views with a dash.

| Fields | Interpretation |
|---|---|
| `complete`, `decoder_checked` | At 24,576, complete evidence and successful decoder checks. Any failed decoder check stops the job. Prefix completeness covers discovery alone. |
| `pins_certified`, `scopes`, `cells`, `parts` | Certified pin-indicator incidences, exhausted supports, observed cells on those supports and minimal parts. The isolated and cycle counts separate the graph regions. |
| `same`, `diff`, `unknown`, `unreported_pairs` | Pair decisions on reported parts and pairs on missing parts. The latter earn no credit. A, B and D have 120 pairs per part. C has no target parts. |
| `masks`, `mask_pairs`, `mask_unknown`, `why` | Evaluated masks, comparisons, unresolved comparisons over those masks and actual retained separators. Each predicate on a submask uses every incident scope. |
| `support_offers`, `projected_frames` | Four candidate offers per changed reading, and two frames per certified scope per record. These are logical operations. |
| `frequency_scopes`, `frequency_conflict`, `frequency_tie` | Correct guesses, views with inconsistent projections, views with all scopes correct for both methods and identical mask counts and partitions. Guesses never get proof credit. `frequency_holes` includes the intentional hole in D. |
| `scopes_first2`, `frequency_first2`, `static_single_exact2`, `static_pair_exact2` | Count exact scope hits out of two per world on the same two indicators. The static controls use full-length first frames only. |
| `raw_correct`, `raw_holes`, `incidence_*`, `shuffled_*`, `one_exception_*`, `missing_*` | Oracle controls. Raw lookup checks every observed address using true scopes. Shuffling preserves class sizes, including B's split. The one-exception control withholds incomplete comparisons. Missing-as-agreement is tested against both D completions. |
| `one_cell_splits`, `forced_B`, `d_unknown`, `hole_refusals` | B splits and independently forced tests, D's two intrinsically undecidable comparisons and the model's abstention on the hidden cell. |
| `fresh_predictions`, `fresh_unknown`, `edited_predictions` | Individual indicator responses over 512 fresh scenes and four modes. Exact reconstruction also requires the residual index. |

## Byte accounting

The deployed model contains a six-byte header. Each dictionary stores width, sorted 16-bit pin IDs, role count, a byte per spelling for the forward map, length-prefixed inverse lists, and unresolved pairs. The index in the sorted list is the residual. A route uses a byte for arity and 16 bits per dictionary ID. A raw route uses eight 16-bit pins. Each response costs one byte, including an unknown. The reader expands this stream in memory. `model_bytes` is the exact serialized size including header, dictionaries, routes and symbols. `raw_bytes` uses the same raw layout. Per-scene role and residual bytes are separate, with one byte each per part. This implementation can reduce the tables while increasing the bytes needed to retain a scene.

`proof_bytes` counts the whole evidence packet, including projected tables, nine-record references, counts on evaluated masks, part relations and their witnesses. No other mask gets a witness. `packet_bytes` also includes the frequency reply and on the full tape the length-prefixed model. Measurements travel through pipes, so sums of proof bytes measure traffic rather than disk usage. The driver reports persistent local file sizes and a conservative sum of parent and largest child peak RSS, including compilation. It keeps no scored tapes, models or witness packets on disk.

## Public toy for the report

Take one isolated edge with identity symbol names. In the hand matching from section 4, give red spellings 0 and 3 role zero. Give blue 0 and 15 role zero and use the identity for the last mode's permutation. In A, red 0 and 3 agree on all 64 mode and blue-setting choices. In B change just the last-mode reading at raw (0, 0) from 0 to 1. In that context red 3 still gives 0. The other 63 agreements remain true. In D suppress that cell. Both completions now fit every observed answer. The learner must leave red 0 versus 3 and blue 0 versus 15 unresolved. This example uses no private world.

The public development command is `python3 -B binary/swap162_run.py --check --out runs/162-dev` in a fresh directory. It exercises the executable boundary with fixed public constants at both sizes. The pinned request uses its own single invocation with a private pilot and the one scored job.
