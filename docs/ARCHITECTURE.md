# Technical Architecture — Industrial Surface-Defect Detector

## 1. System Overview

The **Industrial Surface-Defect Detector** is a full-stack unsupervised visual anomaly detection platform built on **PatchCore** with a **FastAPI** inference backend, **SQLite** inspection history store, and **React + Tailwind CSS** operator dashboard. It supports all **15 MVTec Anomaly Detection (AD)** categories (5 surface textures and 10 manufactured objects).

```
┌───────────────────────────┐        HTTP /api/*         ┌────────────────────────────────────────┐
│   React + Vite Frontend   │ ─────────────────────────► │        FastAPI Backend (Port 8000)     │
│       (Port 5173)         │                            │                                        │
│  • Dashboard              │ ◄───────────────────────── │  • Validation & PIL Image Decoding     │
│  • New Inspection (Tri-   │   JSON + Base64 Heatmaps   │  • PatchCorePipeline (WideResNet50)    │
│    View Localization)     │                            │  • 15 Coreset Memory Banks (5000x1024) │
│  • Inspection History     │                            │  • Category-Selective Scoring Policy   │
│  • Model Analytics        │                            │  • SQLite Inspection History Store     │
└───────────────────────────┘                            └────────────────────────────────────────┘
```

---

## 2. Machine Learning Architecture (PatchCore)

### 2.1 Frozen Backbone Feature Extractor
- **Backbone**: `wide_resnet50_2` truncated at layer 3 (`nn.Sequential(*list(base.children())[:7])`).
- **Weights**: Loaded from `backend/weights/feature_extractor.pth` (frozen during training and inference).
- **Input Preprocessing**:
  1. Convert to `RGB`
  2. `Resize((256, 256), interpolation=BICUBIC)`
  3. `CenterCrop(256)`
  4. `ToTensor()` + ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Feature Map Output**: `(1, 1024, 16, 16)` → reshaped to `256` local patch embeddings of dimension `1,024`.

### 2.2 Category-Specific Coreset Memory Banks
- Stored in `backend/weights/memory_banks.pth` as a dictionary mapping each of the 15 categories to a `(5000, 1024)` float32 tensor.
- During offline training, patch features from defect-free `train/good` images are subsampled via greedy **k-center (Farthest Point Sampling)** coreset selection with Johnson-Lindenstrauss random projection (`d=128`) to bound memory and latency while maximizing nominal feature space coverage.
- At inference time, each of the 256 query patch vectors is matched to its nearest neighbor in the category memory bank via Euclidean distance (`torch.cdist`), yielding a raw `16 × 16` anomaly distance map.

### 2.3 Category-Selective Scoring Policy
Empirical error analysis revealed that convolutional zero-padding creates boundary feature artifacts on **centered objects** photographed against uniform backgrounds, causing high false-positive rates when taking the raw global maximum across all 256 patches. Conversely, **textures** and **edge-reaching objects** frequently contain real defects at the image perimeter where border masking would reduce recall.

Therefore, production inference preserves the **full unmasked `16 × 16` anomaly map** for heatmap localization while selecting the image-level score aggregation by category:

| Category Group | Categories | Image-Level Scoring Mode | Rationale |
| :--- | :--- | :--- | :--- |
| **Centered Objects (6)** | `bottle`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `toothbrush` | `border_masked_topk` (`pad=1`, `k=5`, inner `14×14` grid) | Suppresses zero-padding corner spikes without hurting centered object recall. |
| **Surface Textures (5)** | `carpet`, `grid`, `leather`, `tile`, `wood` | `original` (unmasked max over full `16×16` grid) | Preserves edge-to-edge sensitivity for surface cracks, tears, and stains. |
| **Edge-Reaching Objects (4)** | `cable`, `screw`, `transistor`, `zipper` | `original` (unmasked max over full `16×16` grid) | Preserves sensitivity to wire edges, fabric borders, screw tips, and leads. |

### 2.4 Heatmap Localization & Overlay
1. Bilinear upsampling of the unmasked `16 × 16` distance map to `256 × 256`.
2. Gaussian smoothing (`sigma = 4.0`).
3. Min-max normalization to `[0, 1]` and Jet colormap rendering.
4. Alpha blending (`alpha = 0.45`) onto the resized input surface image.

---

## 3. Experimental Upgrade & Anti-Leakage Protocol

All dataset augmentation, memory-bank rebuild, threshold calibration, and evaluation experiments reside in `experiments/` and **never overwrite production weights** in `backend/weights/`:

1. **Dataset Verification Gate (`experiments/dataset/verify_dataset.py`)**: Confirms all 15 MVTec AD categories, image counts, ground-truth masks, and image decodability before any training begins.
2. **Leakage-Free Split (`experiments/augmentation/augment_dataset.py`)**: Splits `train/good` 80/20 at the image level *before* augmentation. The 20% held-out validation set remains strictly unaugmented.
3. **Conservative Category-Aware Augmentation**: Applies physically valid flips/rotations/translations (with edge-pixel padding to avoid black border triangles) and mild brightness/contrast/gamma jitter only to the 80% training split.
4. **Experimental Memory Banks (`experiments/training/rebuild_memory_banks.py`)**: Rebuilds `(5000, 1024)` coreset banks from original + augmented training features and saves them to `experiments/results/upgraded_memory_banks.pth`.
5. **Defect-Free Threshold Calibration (`experiments/calibration/recalibrate_thresholds.py`)**: Evaluates `P95`, `P97`, `P99`, and `P99.5` thresholds strictly on the held-out unaugmented validation split — never using test images or defective samples.
6. **Head-to-Head Evaluation (`experiments/evaluation/evaluate_upgraded.py`)**: Benchmarks original vs upgraded models on the exact same untouched MVTec AD test set across all 15 categories.

---

## 4. API & Persistence Layer

- **SQLite Inspection History (`backend/app/core/history_store.py`)**: Persists every inspection result (metadata, anomaly score, threshold, scoring mode, latency, base64 heatmaps) in `backend/inspection_history.db`.
- **Key REST Endpoints (`/api`)**:
  - `GET /api/health` — Service status, inference device, and loaded category count.
  - `GET /api/categories` — All 15 MVTec AD categories with active scoring policy and threshold.
  - `GET /api/models` — Supported model architectures (`patchcore`, `autoencoder`).
  - `GET /api/artifacts/status` — Real-time weight availability across all 15 categories.
  - `POST /api/inspect/{model_type}/{category}` — Validates upload, runs real model inference (no mocking), persists result, and returns JSON + base64 heatmap & overlay.
  - `GET /api/inspections`, `DELETE /api/inspections/{id}`, `DELETE /api/inspections` — Persistent history CRUD.
  - `GET /api/stats` — Aggregated inspection counts, defect rate, average latency, and per-category breakdown.
