# Build verification
- Python compilation: passed.
- JavaScript syntax check (`node --check frontend/app.js`): passed after correction.
- `pytest -q tests/test_workflow.py`: 1 end-to-end API integration test passed; covers invalid CSV, synthetic dataset activation and preview, statistics, all three models, independent participant groups, validation-based selection, model prediction, malformed input, What-if, simulation, baseline/drift exclusion of simulation, experiment activation, report PDF/CSV, uploaded CSV and reset. Test runs in isolated storage.
- Live browser end-to-end: attempted; Chromium returned `ERR_BLOCKED_BY_ADMINISTRATOR` on localhost. The default ports were also occupied in the build environment. Do not claim browser tests passed. Included browser smoke test can be run locally.
- Real WESAD archive download and feature conversion on actual files: not tested; external data download unavailable in environment. The converter has been compiled, not validated on original files. No WESAD evaluation metrics have been produced.
- Hardware integration: not tested. No physical sensor connected.
