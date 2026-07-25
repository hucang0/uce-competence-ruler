# UCE competence ruler

Code-only implementation of the cross-species regenerative competence ruler.

This repository intentionally contains **scripts only**: no single-cell data,
embeddings, numerical results, rendered figures, reports, or manuscript files.
Public inputs are described by accession and URL in `config/datasets.json`.

## Inspect the workflow

```bash
python scripts/audit_release.py
python scripts/download_data.py --list
python scripts/run_analysis.py --list
python scripts/generate_figures.py --list
```

These commands require only Python 3.10+ and do not download or generate
anything.

## Run the analysis

Create the full environment:

```bash
conda env create -f environment.yml
conda activate competence-ruler
```

Then use the three entry points in order:

```bash
# 1. Download selected public inputs.
python scripts/download_data.py --dataset E-MTAB-7716 E-MTAB-9104 --extract

# 2. Inspect and run named preparation, UCE, and analysis stages.
python scripts/run_analysis.py --pipeline frog --dry-run
python scripts/run_analysis.py --pipeline frog

# 3. Render figures after the required result tables have been generated.
python scripts/generate_figures.py --all
```

UCE inference additionally requires the published checkpoint and token assets
listed by `python scripts/download_data.py --group uce --dry-run`, a
CUDA-capable GPU, and explicit acceptance of the large downloads.

## Layout

| Path | Purpose |
|---|---|
| `scripts/` | Download, orchestration, rendering, and release-audit entry points |
| `analysis/*/scripts/` | Preparation and analysis implementations |
| `figures/scripts/` | Main and supplementary figure renderers |
| `src/bmi_uce/` | Minimal checkpoint-compatible UCE inference code |
| `config/` | Public dataset and figure registries |

Generated inputs and outputs are excluded by `.gitignore`. The repository does
not bundle third-party datasets or model assets; their original licenses and
terms continue to apply. See `THIRD_PARTY_NOTICES.md`.
