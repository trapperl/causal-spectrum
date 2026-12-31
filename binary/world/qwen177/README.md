# 177 · Structured Qwen3 inference under a forecast veto

[Design and review](../../../desk/177.md) · [Official model at the fixed revision](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137)

This package works independently of the multimodal trainers. The question is how much BF16 storage the first uninterrupted sequence of accepted edits saves. A failure on the first edit is a valid result of **zero bytes saved**. A different ordering could yield a different size.

## What the swap checks

A history is a token prefix. A candidate replaces part of the computation of the next-token distribution. Every accepted change has to preserve the full distribution at every tested history, including the prefixes reached by continuing a sampled path. Equality of all such conditionals would preserve the joint law by the chain rule. We enumerate a finite sample of histories and allow only measured numerical variation. A passing sample cannot establish equivalence for all possible continuations.

[The tape builder](tapes.py) takes eight tokens from each of 16 original stems. The original model draws two independent 16-token continuations per stem from the entire softmax at temperature one, without filtering or EOS truncation. This gives 512 prediction sites, including repeated prefixes. Discovery sees the first eight stems. The veto sees all 16. We seal the edit chain before sampling another 16 stems with a different seed. No held-out decision feeds back into the model. Perplexity here measures the likelihood of the teacher's own draws. It does not measure quality on human writing.

## How a candidate is built

1. [Rank](search.py) neurons by mean squared gated activation times squared output-column norm. Sum the analogous terms within each attention head and KV group. Rank layers by mean squared residual change. These estimates only set the test order.
2. At every eighth layer form a nonnegative profile of each residual coordinate's positive and negative activation mass by prompt draw. [Compute](discover.py) rows of
   $W = D_r^{-1} M D_c^{-1} M^T$
   after removing empty support. For each channel, try its three strongest neighbors by two-way affinity. Factor the observed joint sign support into Cartesian blocks by shrinking missing combinations. Within dependent blocks, propose disjoint coordinate contrasts in order of sign agreement, then affinity. A missing combination can reflect limited coverage. Independent panels can produce zero proposals.
3. Cycle through one neuron, one Q head, one KV group, one residual contrast and one decoder layer, skipping exhausted or already removed structures. The order is fixed before any swap test. A veto ends the entire sequence. There is no search for a more favorable next candidate after a veto.
4. [Slice the actual tensors](structure.py) before [inference](engine.py). A neuron cuts gate and up rows plus a down column. Removing Q also cuts the output columns and removes KV if orphaned. A KV removal drops its dependent Q heads. Retain an explicit mapping for uneven groups. A residual identification removes one global coordinate, projects writes to surviving coordinates, combines the two gamma-weighted read columns and counts both coordinates in RMS normalization. A removed layer is never read. Report actual tensor bytes separately from runtime allocations and disk.

## Numerical noise and counterexamples

[The 1/2/4/8 adaptation](evidence.py) compares predictions, unlike the [original grouping test](../../../jepa/STOP_PROTOCOL.md). For each prefix subtract the original winner's logit from **every** vector, using that same coordinate throughout. These are log odds. Repeat the original BF16 computation with causal right padding, leaving the scored positions unchanged. Different matrix shapes can change rounding. These deterministic layouts share inputs and cannot supply independent statistical trials.

* The eight even pads from 2 through 16 define a reference envelope of maximal absolute movement **per vocabulary coordinate per prefix**.
* At cumulative counts 1, 2, 4 and 8 of the disjoint odd pads, check whether the observed maxima cover that reference in all coordinates. Freeze at the first covering look, capped at the reference. If uncovered, require exact equality. Identical repeats give zero allowance. Never admit a top-1 change.
* Compare the physically altered cumulative model against the original, without resetting the baseline after a pass. Any excess on any coordinate breaks that prefix. KL and average accuracy cannot authorize an edit.
* [R136](../../../docs/quantum.md#r136) retains every failed site as a row-major offset into the private calibration tape. A site retains its entire prefix and its earlier continuation history. On the first conflict replay every admitted cumulative version over the complete tape, including every witness. Preserve new conflicts, withdraw the earliest broken edit and its descendants, and stop. Held-out failures count against the sealed result and cannot select another model.

## Local model and comparison

[The source reader](source.py) validates the Apache-2.0 card and license, checks the Hub revision, file sizes, digests and tensor index, then rechecks local content and headers before use. It opens only the tensors needed for one layer at a time. The [3-bit control](rounding.py) packs the unmodified model on the GPU, seven symmetric levels and one BF16 scale per 128 values. It expands one matrix at a time. Norm vectors stay BF16. Packed storage is 12,798,793,728 bytes. No rounding enters the structured model.

The [job](job.py) keeps source, private tapes, counterexamples, recipe and checkpoints under its own ignored run directory. At or below 22 decimal GB, export the sliced BF16 weights and check identical held-out logits on reload. Only load the whole result at or below the 17 GiB tensor allowance inside the 18 GiB allocator cap. Otherwise use streamed GPU generation. Report a budget-limited case separately from a result larger than the physical card. The sampled comparison uses full-vocabulary KL in nats, top-1 agreement and next-token perplexities on identical targets. A separate prompt checks eight greedy steps.

After an authorized completed run, [local.load](local.py) opens the sealed structured model in the tested mode. From the same project environment and code pin, use the following Python interface privately. Loading an oversized result re-verifies the entire original source. Each streamed token requires a disk pass. This interface uses raw text completion and recomputes short prefixes, up to 256 tokens including the output. The job does not launch an inference service.

```python
from binary.world.qwen177.local import load, complete

tokenizer, model = load()
continuation = complete(tokenizer, model, prompt, steps=8)
```

Only a pinned request and the owner's local approvals can start the job. [CPU preflight](check.py) requires every test to run, including a tiny comparison to Transformers Qwen3, Torch packing and safetensors reload. For development without Torch, standard unittest discovery also exercises the shared decoder on NumPy arrays and explicitly skips Torch-only tests.
