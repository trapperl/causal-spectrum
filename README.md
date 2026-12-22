# Causal Spectrum

**Which differences can a predictive model safely ignore?** Two observations can look different and behave identically. Others look identical until an action reveals what changed. This project studies how training pairs, eigenvectors and predictive memory affect that distinction.

## Start here

| Goal | Open |
|---|---|
| Run the small JEPA experiment | [Notebook with recorded outputs](jepa_context_experiment.ipynb) |
| Follow the proof from contexts to eigenvectors | [Contextual equivalence](docs/context.md) |
| Find an earlier proof, study, or experiment | [Index of 233 research documents](RESEARCH_INDEX.md) |
| Look up an R-number | [Quantum study register](docs/quantum-index.md) and [four proof notes](docs/quantum.md) |
| Compare DINOv2 with JEPA | [Visual features, PCA and alignment](docs/dinov2.md) |
| Check archive provenance | [Inventory and publication edits](ARCHIVE.md) |

## Reproduce the experiment

Use Python 3.12 with NumPy and Jupyter. From the repository root run

~~~sh
python -m pip install -r requirements.txt
python -m jupyterlab jepa_context_experiment.ipynb
~~~

Run all cells in order. The notebook generates its own data. No downloads, GPU or credentials are needed after setup.

The spectral method recovered the intended grouping in all 24 constructed tables. A separate small neural encoder fit each table at each of five initializations. At 128 sampled entries per table, spectral recovery was 100% with both neighbors visible and 57.9% with one hidden. Each condition used the same draws. The model saw all four input patterns in training, and the block boundaries were known. These measurements describe a controlled example. Generalization to new tasks and benefits for larger models remain open.

## Mathematical archive

The [quantum-computation collection](research/bqp-cancellation-geometry/README.md) and [Sudoku and exact-one collection](research/bqp-cancellation-geometry/sudoku/README.md) preserve the earlier proof drafts, experiments, software and results with their original directory structure. The notebook dependencies cover only the JEPA experiment. Individual archive documents describe their own environments.

Read the [joint proof audit](research/bqp-cancellation-geometry/joint_proof_audit.md) and [latest universal proof attempt](research/bqp-cancellation-geometry/sudoku/universal_attempt.md) alongside the individual results. Neither P versus NP nor P versus BQP is settled by this work.
