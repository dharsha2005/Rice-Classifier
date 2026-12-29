# Inference setup

Install requirements.txt in a virtual environment. Restore your trusted training outputs
hybrid_xgboost_model.joblib and hybrid_scaler.joblib from the same training run into
results/models/hybrid_xgboost/. Never load untrusted pickle or joblib files.
Run `python -m uvicorn api:app` and inspect /health. Missing files return a degraded health
status and inference returns HTTP 503. Presence alone does not validate compatibility.
The training CSV is optional when using the matching built-in feature schema.
The rice gate is optional. If unavailable the API explicitly reports bypass. Bulk scenes
use their own multi-grain inspection rather than a single-grain gate.
