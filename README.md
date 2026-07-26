# UCE competence ruler

Minimal reproducibility code for the five analysis-based main figures
(Figures 2–6) and nine supplementary figures. The repository contains no raw
data, precomputed embeddings, processed result tables, copied figure source
data, or schematic-only plotting code.

## Run

Use Python 3.10 on Linux with a CUDA-capable NVIDIA GPU. Install a CUDA build
of PyTorch appropriate for the machine, then install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and unpack every public dataset and released model asset:

```bash
python download_data.py all --accept-large-downloads
```

Analyze those inputs following the paper and generate all figures:

```bash
python generate_figures.py
```

The second command resumes completed stages automatically. To inspect the
pending stages without running them:

```bash
python generate_figures.py --dry-run
```

## Compute

The full run is intentionally substantial because it recreates the analysis
rather than redrawing deposited tables. Downloads are about 40 GB and include
the ESM2-15B checkpoint and published UCE assets. Native frog protein
embedding and all UCE inference stages require CUDA; allow substantial GPU
memory, disk space, and runtime.

Generated raw data, intermediate matrices, embeddings, result tables, and
figures remain untracked. Interrupted downloads and embedding stages can be
resumed.

## Files

- `download_data.py` downloads and unpacks the public inputs.
- `generate_figures.py` runs analysis and generates the figures.
- `analysis/` contains the methods called by the figure command.
- `renderers/` contains plotting code called by the figure command.

Downloaded datasets and model assets remain subject to their original terms.
