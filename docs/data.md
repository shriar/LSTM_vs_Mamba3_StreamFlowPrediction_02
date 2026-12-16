# Data

## Source

The study uses the CAMELS v1.2 (RAL v2.0) dataset with Daymet daily forcing:

- Zenodo DOI: https://doi.org/10.5281/zenodo.15529996
- Landing page: https://ral.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-large-sample-studies-dataset-downloads

`data/manifest.json` records the archive URLs, byte sizes, MD5 and SHA-256 checksums,
and the array/shape metadata. `data/raw/layout.json` records the archive member layout.

## Tracked files in `data/`

| File | Content |
|---|---|
| `split.json` | fixed 15/4/15 water-year split and SHA-256 specification |
| `manifest.json` | CAMELS v1.2 download and preprocessing metadata |
| `gauge_ids.csv` | the 671 basin identifiers |
| `preprocessed/attrs_order.json` | ordering of the 35 static attributes |
| `raw/layout.json` | expected archive layout |
| `us_states.geojson` | public state boundaries for the map figure |

Large inputs, extracted arrays, pickles and run outputs are not tracked; they are
listed in `.gitignore`.

## Building the dataset

```bash
python -m streamflow_benchmark.core.data_utils --build
python -m streamflow_benchmark.core.data_utils --split
```

- `--build` downloads and verifies the CAMELS v1.2 archive and attribute tables, extracts
  them and writes the `x / y / c` arrays. It needs roughly 20 GB of free disk space.
- `--split` writes `data/pickles/{train,val,test}.pkl` and the split specification.
- `--verify` checks the tracked split digest.

## Splits

The record spans 1980-10-01 to 2014-09-30:

| Split | Dates | Water years | Steps |
|---|---|---|---:|
| Train | 1980-10-01 to 1995-09-30 | 15 | 5,478 |
| Validation | 1995-10-01 to 1999-09-30 | 4 | 1,461 |
| Test | 1999-10-01 to 2014-09-30 | 15 | 5,479 |

Each scored slice is preceded by 730 days of context inputs taken from the preceding
slice; targets are never borrowed. The test slice is locked behind `eval_test.py` and the
pre-registered manifest in `recipes/eval_manifest.json`.
