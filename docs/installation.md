# Installation

## Requirements

The reported runs used:

- Python 3.13.18
- PyTorch 2.13.0+cu130 and CUDA 13.0
- numpy 2.5.4, pandas 3.1.0, scipy, matplotlib
- geopandas, shapely, pyproj, tqdm, pypdf
- mamba-ssm 2.3.2.post1
- causal-conv1d 1.7.0
- one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)

The complete pinned list is in `requirements.txt`.

## Steps

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# HydroDL (MHPI) supplies the CuDNN LSTM wrapper and is not on PyPI:
pip install git+https://github.com/mhpi/hydroDL.git

# Install the local package in editable mode:
pip install -e .
```

Without an editable install, prefix commands with `PYTHONPATH=src`.

`mamba-ssm` and `causal-conv1d` are needed only for Mamba-3 runs. The data build and
the statistical/table utilities use only numpy, pandas, scipy and matplotlib.

## Notes

- Run commands from the repository root. `streamflow_benchmark.core.paths` resolves all
  data, output and results directories relative to the repository root, independent of
  the current working directory.
- A CUDA-capable GPU is required for training and for the CUDA-gated tests. CPU-only
  environments can still run the data build, the statistical analyses and the
  table/figure scripts that read completed result CSVs.
- Set `PYTORCH_CUDA_MEM_FRACTION` (0–1) to cap the CUDA allocator on small-memory GPUs.
