<div align="center">

# 🚦 DG-STAF

### Dynamic Gated Spatio-Temporal Adaptive Fusion for Cross-Source Multimodal Entity Alignment in Roadside Edge Systems

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Entity%20Alignment-8A2BE2)
![Domain](https://img.shields.io/badge/Domain-ITS%20%2F%20IoT-0A9396)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## ✨ Overview

DG-STAF aligns traffic entities across two sources (road records on one side, roadside camera data on the other) by fusing **four distance matrices** (structural, semantic, literal, visual) instead of fusing embeddings.

- 📏 **TR-BC**: a traffic-robust Bray–Curtis distance between entity embeddings.
- 🎚️ **DCG (Dynamic Confidence Gating)**: reads each modality's reliability from the spread of its current distance matrix, with no labels needed.
- 🧭 **STAF (Spatio-Temporal Adaptive Fusion)**: scenario-conditioned cross-attention that sets the fusion weights from the spatial and temporal context.
- 🔗 **Sinkhorn OT + reciprocal verification**: global one-to-one assignment.

---

## 📁 Repository Structure

```
DG-STAF/
├── models/                      # DG-STAF model
│   ├── dgstaf.py                #   full model, TR-BC distance, loss
│   ├── gated_fusion.py          #   DCG
│   ├── spatio_temporal.py       #   STAF
│   ├── alignment.py             #   Sinkhorn OT, top-K smoothing, reciprocal matching
│   └── encoders.py              #   GAT / text / visual encoders
├── utils/                       # data loading, distances, metrics (Hits@1/10, MRR)
├── scripts/
│   ├── synchronize_data.py      #   builds the benchmark tensors from the CSV files
│   ├── cv_runner.py             #   5-fold cross-validation
│   ├── cv_paired.py             #   paired bootstrap tests
│   ├── edge_timing.py           #   inference time and memory
│   └── dummy_data.py            #   synthetic data for a smoke test
├── configs/dgstaf.yaml          # default configuration
├── data/                        # data notes and a small labelled sample
├── tests/test_dgstaf.py         # unit tests
├── train.py   test.py           # training / evaluation
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/SunnyKing342/DG-STAF.git
cd DG-STAF
conda create -n dgstaf python=3.10 -y && conda activate dgstaf
# install PyTorch first (CUDA build recommended): https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

---

## 🗂️ Data

📖 **[Click here for the data guide → `data/README.md`](data/README.md)** (sources, licences and how to obtain them)

🧪 **[Labelled sample → `data/sample/README.md`](data/sample/README.md)**: 60 labelled source roads with 200 candidate targets, in the exact CSV format the code reads.

| Item | Availability |
|---|---|
| BjTT, OpenStreetMap, Mapillary | download from the original providers (follow their licences) |
| Open reconstruction (570 sources, 1,570 targets) | on request, under a non-commercial data-use agreement |
| Labelled sample | ✅ included in this repository |
| Original BjTT–DAIR-V2X pair file | 🔒 not released (privacy) |

---

## 🚀 Quick Check (no real data needed)

```bash
python scripts/dummy_data.py --out data/toy      # synthetic benchmark
python train.py --config data/toy/config.yaml
python test.py  --config data/toy/config.yaml
python -m unittest discover -s tests -v          # unit tests
```

> The toy data is synthetic. It only checks that the pipeline runs and says nothing about accuracy.

---

## 🔁 Reproduce

With the open reconstruction placed under `data/` (see the data guide):

```bash
python scripts/synchronize_data.py --variant n0
python scripts/cv_runner.py --variant n0 --designs rz_unif,rz_dcg,pos_rz_unif,pos_rz_dcg --no_ot
python scripts/cv_paired.py --variant n0 --designs rz_unif,rz_dcg,pos_rz_unif,pos_rz_dcg
python scripts/edge_timing.py
```

Environment flags (`EDGES_NAME`, `SYNC_NAME`, `RES_NAME`, `GEO_FOLDS`) select graph, output and split variants. See the comments at the top of each script.

⚠️ These commands reproduce the **GPS and variance controls on the open reconstruction** reported in the paper. The main BjTT+DAIR-V2X results rely on a pair file that is not released.

---

## 📝 Citation

The paper is under review. A citation entry will be added here once it is available.

---

## 📜 License

Code: **MIT** (see [`LICENSE`](LICENSE)). Data: see [`data/README.md`](data/README.md).
