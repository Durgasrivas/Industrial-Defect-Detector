# Live Demonstration Guide — Industrial Surface-Defect Detector

Use this guide to run a smooth, reproducible academic demonstration of the system.

---

## 1. Starting the Application

Open **two terminals** at the project root (`Industrial-Defect-Detector/`):

### Terminal 1 — FastAPI Backend
```powershell
python backend/run.py
```
Wait until the log confirms:
`Successfully loaded 15/15 category memory banks on cpu` (or `cuda`).
- Backend base URL: `http://127.0.0.1:8000`
- Interactive Swagger API Docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — React Frontend
```powershell
cd frontend
npm run dev
```
- Web Application URL: `http://localhost:5173`

Verify the top-right header pill shows **API Online** (green indicator) and **15 Categories**.

---

## 2. Recommended 5-Minute Demo Walkthrough

### Step 1: Dashboard Overview (`Dashboard` tab)
- Point out the live inspection summary cards (**Total Inspections**, **Defects Found**, **Normal Surfaces**, **Defect Rate**).
- Highlight the **Active Pipeline** card showing `PatchCore`, `WideResNet50`, `15 / 15` loaded categories, and overall benchmark Image/Pixel ROC-AUC.
- Show the interactive 15-category **ROC-AUC Performance Chart**.

### Step 2: Normal Surface Inspection (`New Inspection` tab)
1. Select **Capsule** (or **Bottle**) from the 15-category dropdown.
2. Notice the Specs panel automatically displays the active **Decision Threshold** and **Scoring Policy** (`Border-Masked Top-5` for centered objects; switch briefly to **Carpet** or **Cable** to show it automatically switches to `Full-Surface Max`).
3. Upload a genuine defect-free test image, e.g. `data/mvtec_ad/capsule/test/good/000.png`.
4. Click **Run Inspection**.
5. Point out:
   - Green **NORMAL** classification badge
   - Anomaly Score below threshold (negative **Anomaly Margin**)
   - Inference latency in milliseconds
   - **Tri-View Localization** (Original Input, Jet Colormap Heatmap, Alpha-Blended Overlay).

### Step 3: Defective Surface Inspection (`New Inspection` tab)
1. Click **New Image** and upload a defective test sample, e.g. `data/mvtec_ad/capsule/test/crack/000.png` or `data/mvtec_ad/capsule/test/poke/000.png`.
2. Click **Run Inspection**.
3. Point out:
   - Red **DEFECTIVE** badge with positive Anomaly Margin
   - The **Anomaly Heatmap** and **Alpha-Blended Overlay** pinpointing the exact crack/poke defect on the capsule shell
   - Downloadable **Heatmap** and **Overlay** PNG buttons.

### Step 4: Persistent Inspection History (`Inspection History` tab)
- Show both inspections persisted automatically in the SQLite backend (`GET /api/inspections`).
- Demonstrate filtering by **Category** and **Status** (`Defective Only` / `Normal Only`).
- Click **View** on a row to open the full inspection detail modal.
- Demonstrate **CSV** and **JSON** export for quality-assurance reporting.

### Step 5: Model Analytics & Swagger API (`Model Analytics` tab + `/docs`)
- Show the **PatchCore vs Autoencoder** benchmark comparison and full 15-category evaluation metrics table.
- Optionally open `http://127.0.0.1:8000/docs` to show the typed OpenAPI specification, `/api/health`, `/api/stats`, `/api/artifacts/status`, and `/api/inspect/{model_type}/{category}`.
