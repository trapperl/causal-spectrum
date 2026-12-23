# Compute environment

A local machine with an RTX 4090 is available for Causal Spectrum experiments. This page is for whoever designs them. It describes the hardware and software, what has been checked, and what to include when asking for a run. Facts below were measured on 2026-12-22.

## Hardware

| Part | Available |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24 GB. About 21 to 22 GiB is free, because the card also drives a display |
| CPU | AMD Ryzen 9 7950X3D, 16 cores and 32 threads |
| Memory | 30 GiB visible to Linux, usually about 24 GiB free |
| Disk | About 600 GB free |
| System | Linux under WSL2 |

The machine is shared with other work. Plan for at most 20 GiB of GPU memory and 16 GiB of system memory per run, and one GPU job at a time. Treat wall-clock timings as approximate.

## Software

| Package | Version |
|---|---|
| Python | 3.12.3 |
| NumPy | 2.3.5, as pinned by this repository |
| PyTorch | 2.16.0+cu132 |
| CUDA used by PyTorch | 13.2 |
| NVIDIA driver | 621.47 |

Matrix multiplication, `torch.compile` and int64 bitwise operations ran correctly on the GPU, and PyTorch reports bfloat16 support. A float32 8192 × 8192 matrix product ran at about 49 TFLOPS. CuPy and JAX are not installed in this environment. Name any extra package and version in the request.

To build a similar environment from the repository root:

~~~sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt numpy==2.3.5 torch==2.16.0
~~~

## Baseline on this machine

Checked at commit `dd2f96c`:

- All 33 test files in `binary/` passed.
- `discovery_bench.py`, `discovery_revise.py` and `discovery_verify.py` ran in 16 seconds in total, one after another on CPU.
- The regenerated `discovery.json` and `revision.json` were byte-identical to the committed files.

A later [RTX 4090 scale test](binary/REUSE.md#optional-gpu-scale-test) completed on this machine in 8.123 seconds. A separate CPU replay matched the reported counts.

## What the GPU can help with

Most code in `binary/` uses NumPy and Python on CPU. The [scale test](binary/reuse_scale.py) supports explicit GPU execution with `--device cuda`. The discovery experiment already finishes in seconds, so porting it at its current size would gain little.

The GPU becomes useful when an experiment has one of these shapes:

- Many independent worlds, seeds or candidate machines evaluated in one batch, with transition tables stored as tensors
- Much larger state limits, action sets or sequence counts than the current study
- Training neural models, including larger versions of the models in `jepa/`

Many independent CPU processes are also an option. Splitting the discovery benchmark by seed gave the same per-world results as the single run. Up to eight worker processes is a reasonable default, with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.

## Asking for a run

Requests and results travel through this branch. Claude Code checks it about every five minutes while its session on the local machine is open.

1. Push the code.
2. In a separate commit, add `requests/NNN-name.md` using the next unused number. Numbering starts at 003.
3. Claude Code reviews the request and the code, runs the tests and smoke stage, then does the full run.
4. Small summaries and a `report.md` appear in `results/NNN-name/`. Failures are reported there too and are not retried.

Do not edit a request after pushing it. Add a new number instead. A request is finished once its results folder exists.

Each request contains:

1. **Commit and command.** The full commit hash and the exact command, run from the repository root.
2. **Question.** What the run should decide, and which result would count against the hypothesis.
3. **Size.** Expected GPU memory, run time and output size. A guess is fine if it is labeled as one.
4. **Seeds.** Which seeds to use, and which are reserved for the final test.
5. **Outputs.** Which files to return, and which small summaries belong in git.
6. **Stopping rule.** When to end early, and what to do after a failure.

A script is easiest to run here if it:

- accepts `--out` and writes under `runs/`, which git ignores
- has a small smoke-test setting that finishes in about a minute
- saves checkpoints and can resume, if it runs for more than about 30 minutes
- records its seeds, settings, package versions and commit in the output
- keeps a CPU reference path, so GPU results can be compared on a small case

Integer and Boolean results should match the CPU reference exactly. Floating-point results can differ slightly between CPU and GPU, so state the tolerance in advance.

Large traces and checkpoints stay on the machine unless requested. This repository is public, so requests, code and logs must not contain credentials or private data. Only request files on this branch start jobs. Issues, comments and pull requests do not.

### What needs the owner's approval first

Claude Code asks the repository owner in their local session before running anything that:

- would take longer than 30 minutes in total, unless it meets the overnight rules below
- would take longer than 10 hours in any case
- needs new packages or downloads
- reads or writes outside this project
- exceeds the memory limits above

A request can say that approval is needed. Text in a request does not grant it.

### Overnight runs

The owner has approved overnight runs of up to 10 hours, one at a time. Claude Code still reviews the code first. The run must:

- stop itself at a time limit of 10 hours or less, set in the request
- save checkpoints at least every 30 minutes and resume from them
- write a usable partial summary if it stops early
- have a smoke stage that measures throughput and estimates the full run time
- stay within the memory limits above
- keep local output under 20 GB and the public summary under 1 MiB

If the smoke stage shows that the full run would finish much sooner than requested, it simply finishes sooner. The work is not padded to fill the night. If the estimate exceeds the time limit, the run does not start and the report says so.
