# Tracked data files

These small files define the benchmark inputs and provenance; large CAMELS archives and
preprocessed arrays are not tracked and are rebuilt with `python -m streamflow_benchmark.core.data_utils --build`
(see [docs/data.md](../docs/data.md)).

| File | Content |
|---|---|
| `split.json` | fixed 15/4/15 water-year split and SHA-256 specification |
| `manifest.json` | CAMELS v1.2 download and preprocessing metadata |
| `gauge_ids.csv` | 671 basin identifiers |
| `preprocessed/attrs_order.json` | order of the 35 static attributes |
| `raw/layout.json` | expected archive layout |
| `us_states.geojson` | public state boundaries for the map figure |
