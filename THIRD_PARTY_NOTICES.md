# Third-party notices

## Universal Cell Embeddings

The minimal checkpoint-compatible model and inference modules under
`src/bmi_uce/` were adapted from:

- Project: Universal Cell Embeddings (UCE)
- Upstream repository: https://github.com/snap-stanford/UCE
- Source revision used by the analysis:
  `9c416007be15ad6753dc84af4468c1dc10421ab9`
- Upstream license: MIT

The released model checkpoint and protein-token assets are not redistributed
in this compact repository. `scripts/download_data.py` retrieves them from the
upstream Figshare records and verifies the deposited MD5 values.

All public biological datasets remain governed by their source repositories
and original studies.
