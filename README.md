# IntelliStress AI
**Wearable-Signal-Based Stress Monitoring and Classification Platform**  
Local academic research prototype — not a medical or psychological diagnostic device.

## 1. Run on macOS (Python 3.11/3.12 recommended)
Open the extracted project folder in VS Code. From its terminal:

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

Terminal 1 (backend):
```bash
cd backend
python3 -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Terminal 2 (from project root):
```bash
cd frontend
python3 -m http.server 5500 --bind 127.0.0.1
```
Open http://127.0.0.1:5500. Backend docs: http://127.0.0.1:8000/docs.
Alternatively run `bash setup_mac.sh` once and `bash start_mac.sh` from the root.

## 2. Windows
Open PowerShell in the project root:
```powershell
py -3 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
Double-click `start_windows.bat`, or use two terminals with `..\venv\Scripts\python.exe` from backend/frontend respectively, with the same commands as above (replace python3). No activation policy change is needed.

## 3. Real research dataset — WESAD
**No real participant dataset is bundled.** Network/DNS restrictions in the build environment prevented downloading the official archive. The separate `data/SYNTHETIC_DEMO.csv` is generated solely to exercise the software; do not report its results as research.

Primary source: Schmidt, P. & Reiss, A. (2018). *WESAD (Wearable Stress and Affect Detection)* [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C57K5T. Dataset entry: https://archive.ics.uci.edu/dataset/465/wesad. Original provider: https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html . The provider permits scientific, non-commercial use with attribution; review the current terms before downloading, processing or sharing.

Paper: P. Schmidt, A. Reiss, R. Duerichen, C. Marberger and K. Van Laerhoven, “Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection,” ICMI 2018. https://doi.org/10.1145/3242969.3242985.

1. Follow the official UCI Dataset Home Page link, review terms and download WESAD. The original archive is large. Extract it outside this application or into a private `data/WESAD` directory. The expected synchronized files are `S2/S2.pkl`, etc. **Only load trusted original pickles** (pickle can execute code).
2. From the project root with the environment activated, run:
```bash
python3 scripts/prepare_wesad.py /path/to/extracted/WESAD --trust-official-pickles
```
3. This writes `data/WESAD_features.csv`. The converter uses 60-second non-overlapping, single-label windows; synchronized wrist EDA (4 Hz), BVP (64 Hz), TEMP (4 Hz), ACC (32 Hz), and labels at 700 Hz. It retains codes 1/2/3 as their original semantic names baseline/stress/amusement; other conditions/transition windows are excluded. It computes aggregate statistics, ACC magnitude and an approximate BVP-derived HR using bandpass filtering and peaks. HR is a research estimate, not a reference-quality measurement. Inspect extracted features and counts before training.
4. Open Upload dataset, select the generated CSV, set source to `WESAD — Schmidt & Reiss (2018), DOI 10.24432/C57K5T; locally extracted 60-second windows`, target `label`, participant `subject_id`. Click Preview & activate.
5. Open Signal analysis, then Model training. Train all three models, check validation macro-F1, independent test report and participant IDs. Download research reports. No results are available until you run the real dataset.

WESAD was recorded in a controlled laboratory study of 15 subjects. It is real recorded data, not a real-time stream and not evidence of clinical diagnosis or real-world generalization. Live simulation is synthetic, and real live hardware requires an external device that supplies compatible feature windows.

## 4. Functional test without downloading WESAD
Upload dataset → Load synthetic sample → Model training → Train all three models → Model performance → Stress prediction → Load development medians → Generate prediction. Explore Explainable AI, What-if, Live monitoring and reports. The sample has 1,125 artificial observations and 15 artificial participants. All metrics are computed by the actual models but are demonstration-only.

## 5. Evaluation methodology
The target is preserved as a string; participant IDs and common metadata are excluded from features. Check the feature list for additional domain-specific leakage. Exact duplicate rows are removed and reported at training. GroupShuffleSplit creates an independent participant holdout; StratifiedGroupKFold creates development folds, with disjoint participant and class-coverage checks. No subject IDs means a stratified row-level split with an explicit limitation. Imputation, variance filtering, scaling and supervised feature selection are fit in the sklearn pipeline within each fold. Optional bounded hyperparameter search runs only on development CV. Model selection is mean macro-F1. Only the selected model is evaluated on the held-out test data. No threshold tuning on test data. Permutation importance is evaluated after selection; local explanation is one-feature-at-a-time median replacement, not SHAP or causation. SVM uses decision scores rather than unvalidated probabilities. Random Forest and logistic outputs are not calibrated. A user should not use the test data repeatedly to choose experimental configurations.

## 6. Architecture and modules
HTML/CSS/JS frontend (Chart.js via pinned CDN with table fallback), FastAPI REST API, sklearn pipeline, Joblib versioned models and SQLite history. Dataset and model metadata persist in `backend/data/`, not the browser file picker. The frontend uses Fetch and polls training and simulator status. The backend also provides a WebSocket endpoint for latest sensor history; hardware ingestion uses precomputed windows. Local artwork is bundled in `frontend/assets/`.

```mermaid
flowchart TD
 A[Official WESAD / user CSV] --> B[Validate and persist dataset]
 B --> C[Exploratory analysis]
 B --> D[Participant-aware split]
 D --> E[Training-only preprocessing and CV]
 E --> F[Select by validation macro-F1]
 F --> G[Independent test and model version]
 G --> H[Saved pipeline inference]
 I[Manual or compatible sensor windows] --> H
 H --> J[Explanations and history]
 J --> K[Dashboard and report export]
```

## 7. API and sensor integration
See `docs/API.md` and interactive Swagger UI. `POST /api/sensors/data` accepts `{"values":{"eda_mean":1.2,"eda_std":0.2,"bvp_mean":0.0,"temp_mean":33.0,"acc_mean":1.0,"hr_mean":72},"source":"hardware-window"}`. Supply all exact features required by the active pipeline; real sensor hardware must calculate the same window definitions/units as training. Do not send instantaneous raw measurements as aggregate features. No physical sensor was tested.

## 8. Tests and limits
Run `python3 -m pytest -q tests/test_workflow.py` from the root. Optional browser tests: `python3 -m pip install playwright && python3 -m playwright install chromium`; start both servers and run `python3 tests/browser_smoke.py` in a clean workspace. See `docs/TESTING.md`.

This is a functional local prototype, not a certified or deployed production service. The full 37-section spec is broader than this build: SHAP is replaced by documented perturbation, no authentication/multi-user cloud deployment, no physical sensor verification, no raw-stream feature extraction service beyond offline WESAD converter, no guaranteed future stress prediction, no real-data results until import, no cancellation of an active training job, limited report formatting, no separate workplace/study timer or advanced drift algorithms. Chart.js uses internet CDN; tables remain usable offline. The UI is responsive by CSS, but browser end-to-end testing was blocked in the build environment. Do not expose this local service to other devices; production deployment requires authentication, TLS, data isolation, retention policy and further security testing. Dataset source for arbitrary uploads is user-declared, not independently certified.

## 9. Troubleshooting
- Backend offline: start Uvicorn from `backend`, verify `/api/health`.
- Port already in use: stop the previous backend/frontend processes; use standard ports 8000 and 5500.
- CSV rejected: inspect target/participant names, numeric features and class count. If participant splits lack class coverage, reduce CV folds or supply more participants; never fall back to random window splitting.
- No chart: internet CDN may be unavailable; tabular fallback appears.
- To clear data, reset dataset, clear history in Settings, then stop backend and remove `backend/data/models/` if you want to delete model artifacts too. Do not share raw or processed participant files without permission.
