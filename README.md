# DG-STAF

Code for *DG-STAF: Spatio-Temporal Adaptive Fusion for Cross-Source Multimodal Entity Alignment in Roadside Edge Systems*.

## Contents
- `models/` DG-STAF model: TR-BC distance, Dynamic Confidence Gating (DCG), STAF fusion, Sinkhorn alignment.
- `utils/` data loading, Levenshtein distance, metrics (Hits@1/10, MRR with pessimistic ties).
- `scripts/cv_runner.py`, `scripts/cv_paired.py` 5-fold cross-validation and paired bootstrap tests.
- `scripts/synchronize_data.py` converts the benchmark CSVs and image features into tensors.
- `scripts/edge_timing.py` inference time and memory.
- `scripts/dummy_data.py` synthetic data for a smoke test.
- `tests/test_dgstaf.py` unit tests (`pytest tests`).

## Install
```
pip install -r requirements.txt
```

## Data
See `data/README.md`. `data/sample/` holds a small labelled sample (60 source roads, their ground-truth targets and 140 distractors, with graph edges). The full reconstruction is available under a data-use agreement (non-commercial). The original BjTT-DAIR-V2X pair file is not released for privacy reasons.

## Quick check (no real data needed)
```
python scripts/dummy_data.py --out data/toy
python train.py --config data/toy/config.yaml
python test.py  --config data/toy/config.yaml
python -m unittest discover -s tests -v
```
The toy data is synthetic and only checks that the pipeline runs.

## Reproduce
```
python scripts/synchronize_data.py --variant n0
python scripts/cv_runner.py --variant n0 --designs rz_unif,rz_dcg,pos_rz_unif,pos_rz_dcg --no_ot
python scripts/cv_paired.py --variant n0 --designs rz_unif,rz_dcg,pos_rz_unif,pos_rz_dcg
python scripts/edge_timing.py
```
Environment flags (`EDGES_NAME`, `SYNC_NAME`, `RES_NAME`, `GEO_FOLDS`) select graph, output and split variants; see the comments at the top of each script.

## Notes
The results in `scripts/` use an open reconstruction (BjTT roads, OpenStreetMap ways, Mapillary frames), not the original BjTT-DAIR-V2X pairs, which are not released for privacy reasons.

## License
Code: MIT. Data: see `data/README.md`.
