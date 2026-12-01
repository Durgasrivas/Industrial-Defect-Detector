# Unsupervised Industrial Surface-Defect Detection System

A full-stack, unsupervised anomaly detection platform for industrial surface inspection supporting all **15 MVTec Anomaly Detection (AD)** categories using **PatchCore (WideResNet50)**, a **category-selective scoring policy**, **FastAPI + SQLite**, and a **React + Tailwind CSS** inspection dashboard.

---

## Key Capabilities

- **All 15 MVTec AD Categories**: 5 surface textures (`carpet`, `grid`, `leather`, `tile`, `wood`) and 10 manufactured objects (`bottle`, `cable`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `screw`, `toothbrush`, `transistor`, `zipper`).
- **Real Unsupervised PatchCore Inference**: Frozen `WideResNet50` layer-3 feature extractor paired with 15 category-specific `(5000 × 1024)` coreset memory banks. Mock/simulated predictions are strictly disabled.
- **Category-Selective Scoring Policy**:
  - **Border-Masked Top-5** (`pad=1, k=5`) for 6 centered objects (`bottle`, `capsule`, `hazelnut`, `metal_nut`, `pill`, `toothbrush`) to eliminate convolutional corner zero-padding false positives.
  - **Full-Surface Unmasked Max-Patch** for 5 surface textures and 4 edge-reaching objects (`cable`, `screw`, `transistor`, `zipper`) to preserve edge defect recall.
  - Full unmasked `16 × 16` anomaly map preserved across all 15 categories for pixel-level defect localization.
- **Tri-View Visual Localization**: Side-by-side original input, Gaussian-smoothed Jet colormap heatmap, and alpha-blended defect overlay (`α = 0.45`) with one-click PNG download.
- **Persistent Inspection History**: SQLite-backed backend history (`GET /api/inspections`, `GET /api/stats`) with category/status filtering, detail modal, and CSV/JSON export.
- **Reproducible Experimental Pipeline (`experiments/`)**: Dataset verification gate, leakage-free 80/20 split, conservative category-aware augmentation, experimental coreset memory-bank rebuild, defect-free validation threshold calibration, and 15-category head-to-head evaluation.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, Vite, Tailwind CSS, Lucide Icons, Axios, Recharts |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, SQLite |
| **Machine Learning** | PyTorch, Torchvision (`wide_resnet50_2`), NumPy, SciPy, scikit-learn, Pillow |
| **Testing** | Pytest, FastAPI TestClient, Vite production build verification |

---

## Project Structure

```
Industrial-Defect-Detector/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes.py              # REST API (/health, /categories, /models, /stats, /inspections, /inspect)
│   │   │   └── schemas.py             # Pydantic v2 request/response models
│   │   ├── core/
│   │   │   ├── history_store.py       # SQLite inspection history persistence
│   │   │   └── logging.py             # Application logger
│   │   ├── ml/
│   │   │   ├── models/
│   │   │   │   ├── patchcore.py       # WideResNet50 feature extractor & PatchCorePipeline
│   │   │   │   └── autoencoder.py     # ConvAutoencoder baseline architecture
│   │   │   ├── utils/heatmap.py       # Bilinear upsampling, Gaussian smoothing, Jet overlay
│   │   │   ├── preprocessor.py        # 256×256 BICUBIC + ImageNet normalization
│   │   │   └── registry.py            # Singleton ModelRegistry & weight loader
│   │   ├── calibrated_thresholds.py   # Category-selective scoring rules & calibrated thresholds
│   │   ├── config.py                  # Settings with .env support
│   │   ├── constants.py               # 15 MVTec AD categories & metadata
│   │   └── main.py                    # FastAPI application entrypoint
│   ├── tests/
│   │   ├── test_api.py                # Core API & architecture tests
│   │   └── test_complete_suite.py     # End-to-end PatchCore, validation & persistence tests
│   ├── weights/                       # Production weights (feature_extractor.pth, memory_banks.pth)
│   ├── requirements.txt
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── components/                # DashboardPage, NewInspectionPage, InspectionHistoryPage, ModelAnalyticsPage
│   │   ├── constants/mvtec.js         # Category specs, policies, thresholds, benchmark AUC scores
│   │   ├── services/api.js            # Axios API client
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
├── experiments/                       # Isolated ML upgrade & benchmarking pipeline
│   ├── dataset/                       # download_mvtec.py, verify_dataset.py, audit_dataset.py
│   ├── augmentation/                  # augmentation_config.py, augment_dataset.py
│   ├── training/                      # rebuild_memory_banks.py
│   ├── calibration/                   # recalibrate_thresholds.py
│   ├── evaluation/                    # evaluate_upgraded.py, generate_comparison_report.py
│   └── results/                       # Reports, manifests, experimental weights (never overwrites production)
├── docs/
│   ├── ARCHITECTURE.md                # Technical architecture & ML design reference
│   └── DEMO_GUIDE.md                  # Step-by-step live demonstration script
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Configure Environment (Optional)
```bash
cp .env.example .env
```

### 2. Install & Start Backend
```bash
pip install -r backend/requirements.txt
python backend/run.py
```
- API Server: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

### 3. Install & Start Frontend
```bash
cd frontend
npm install
npm run dev
```
- Dashboard UI: `http://localhost:5173`

---

## Running Automated Tests

```bash
python -m pytest backend/tests/test_api.py backend/tests/test_complete_suite.py -v
```

Build verification for the React frontend:
```bash
cd frontend
npm run build
```

---

## Experimental ML Pipeline (MVTec AD Upgrade Workflow)

All experimental artifacts are saved under `experiments/` so production weights in `backend/weights/` are never overwritten during experimentation:

```bash
# 1. Download & verify all 15 MVTec AD categories
python experiments/dataset/download_mvtec.py --cleanup-cache
python experiments/dataset/audit_dataset.py
python experiments/dataset/verify_dataset.py

# 2. Controlled category-aware augmentation (80/20 split BEFORE augmentation)
python experiments/augmentation/augment_dataset.py

# 3. Rebuild experimental (5000 x 1024) PatchCore memory banks
python experiments/training/rebuild_memory_banks.py

# 4. Calibrate thresholds on held-out unaugmented validation images
python experiments/calibration/recalibrate_thresholds.py

# 5. Evaluate original vs upgraded on the untouched MVTec AD test set
python experiments/evaluation/evaluate_upgraded.py --model original
python experiments/evaluation/evaluate_upgraded.py --model upgraded
python experiments/evaluation/generate_comparison_report.py
```

---

## Additional Documentation

- [Technical Architecture](docs/ARCHITECTURE.md)
- [Live Demonstration Guide](docs/DEMO_GUIDE.md)
# Industrial-Defect-Detector
