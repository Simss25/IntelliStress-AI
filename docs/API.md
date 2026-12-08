# API reference
All ordinary success responses use `{ "success": true, "data": ... }`; HTTP failures use FastAPI `detail` with a 4xx/5xx code. Swagger: http://127.0.0.1:8000/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Connectivity |
| GET | /api/system/status | Active data, model, training, history |
| POST | /api/data/preview or /api/data/upload | Multipart file, target, group, features JSON array, provenance |
| GET | /api/data/status or /api/data/summary | Persisted dataset metadata and preview |
| GET / POST | /api/data/sample | Download / activate synthetic test data |
| DELETE | /api/data/reset | Clear active dataset and model pointer |
| GET | /api/data/quality | Quality heuristic and metadata |
| GET | /api/analysis | Statistics, histograms, correlations, PCA |
| POST | /api/train | JSON seed, folds, test_size, tune, percentile |
| GET | /api/train/status | Actual training stage and outcome |
| GET | /api/model/status | Active model and compatibility |
| GET | /api/model/performance or /api/model/comparison | Evaluation |
| POST | /api/predict or /api/explain/local | JSON values map, source, save |
| POST | /api/predict/what-if | Hypothetical result, not saved |
| GET | /api/explain/global | Evaluation and permutation importance |
| GET | /api/predictions/history | Latest saved predictions |
| GET | /api/experiments | Model version history |
| POST | /api/experiments/{id}/activate | Restore compatible model |
| POST | /api/sensors/data | Compatible numeric window features |
| GET | /api/simulator/next | Generate and persist labeled demo window |
| GET | /api/monitoring/history | Sensor history |
| WS | /ws/live | Latest sensor record every 2 seconds |
| GET | /api/baseline or /api/drift | Descriptive reference / shift |
| GET / POST | /api/events | Personal event logs |
| GET | /api/trends | Prediction, event, sensor history |
| POST | /api/assistant/message | Local rule-based answer, JSON text |
| GET | /api/reports/{dataset,model,monitoring}?format=pdf/csv/json | Report download |
| DELETE | /api/history | Clear local record history |
