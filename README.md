# SENTINEL — Explainable Network Intrusion Detection & Threat Analytics Platform

SENTINEL is a full-stack defensive cybersecurity machine learning application designed to classify network flow records, explain individual and global predictions with **SHAP**, persist threat telemetry in SQLite/PostgreSQL, and present actionable insights through a Security Operations Center (SOC) dashboard.

---

## Problem Statement & Motivation

Modern networks generate high-volume flow telemetry where malicious activity (Denial of Service, DDoS, Port Scans, Brute Force, Botnets, and Web Attacks) represents a minority of traffic hidden among benign flows. Accuracy alone is misleading on imbalanced intrusion detection data, and opaque "black-box" alerts slow down SOC triage. SENTINEL addresses both challenges by:

1. Training and comparing multiple classifiers using **imbalance-aware metrics** (Macro-F1, Recall, Precision, False Positive Rate, False Negative Rate, ROC-AUC).
2. Preventing data leakage through deduplication, identifier stripping, and train-only fitted preprocessing pipelines.
3. Providing **SHAP explainability** (with transparent model-specific fallbacks) so analysts see *which flow features* drove a detection.

---

## Main Features

- **Robust Data Ingestion (`backend/app/ml/data_loader.py`)**: Multi-CSV support, whitespace/slash column normalization, duplicate column stripping, `Inf`/`NaN` handling, CIC-IDS2017 attack label normalization, and automated validation reporting.
- **Binary & Multiclass Modes**: Defaults to `binary` (`BENIGN` vs `ATTACK`) while supporting `multiclass` (`BENIGN`, `DoS`, `DDoS`, `PortScan`, `Brute Force`, `Botnet`, `Web Attack`, `Infiltration`).
- **Exploratory Data Analysis (`backend/app/ml/eda.py`)**: Generates class balance, missing values, correlation heatmap, feature distribution, and preliminary feature importance charts under `reports/figures/`.
- **Leakage-Safe ML Pipeline (`backend/app/ml/train.py`)**: Trains and compares **Logistic Regression**, **Random Forest**, and **XGBoost**, selects the best model via composite Macro-F1 / Recall / (1 - FPR) score on validation data, evaluates once on a held-out test set, and verifies Joblib reload prediction parity.
- **SHAP Explainability (`backend/app/ml/explain.py`)**: Global SHAP summary importance and on-demand per-prediction signed feature contributions (`TreeExplainer` / `LinearExplainer`), plus documented intrinsic importance fallback.
- **FastAPI REST API (`backend/app/main.py`)**: Startup model loading, Pydantic validation, single & non-blocking batch CSV inference, downloadable CSV reports, SQLAlchemy persistence, and structured JSON logging.
- **Next.js SOC Dashboard (`frontend/`)**: 7 responsive dark-mode SOC views built with TypeScript, Tailwind CSS, and Recharts.

---

## Architecture

```mermaid
flowchart LR
    CSV["CIC-IDS2017 / Demo CSVs"] --> ML["ML Pipeline (Ingest -> EDA -> Train -> SHAP)"]
    ML --> Artifacts["models/*.joblib + reports/"]
    API["FastAPI Backend"] -->|Startup Load| Artifacts
    API <--> DB[("SQLite / PostgreSQL")]
    UI["Next.js SOC Dashboard"] <-->|REST API| API
```

For detailed lifecycle diagrams (training, single prediction, and batch processing), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Technology Stack

- **Machine Learning**: Python 3.11+, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Joblib
- **Backend**: FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2.x, SQLite (dev) / PostgreSQL + psycopg3 (prod)
- **Frontend**: Next.js 14, TypeScript, React 18, Tailwind CSS, Recharts, Lucide Icons
- **DevOps & Quality**: Docker, Docker Compose, Pytest, Ruff, Vitest, Testing Library, ESLint, GitHub Actions

---

## Dataset Source, Attribution & Preparation

SENTINEL targets the **CIC-IDS2017** benchmark dataset created by the Canadian Institute for Cybersecurity (University of New Brunswick):

- Reference & Attribution: <https://www.unb.ca/cic/datasets/ids-2017.html>
- Please cite the original authors (Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization"*, ICISSP 2018) when using CIC-IDS2017.

### Using Real CIC-IDS2017 Data

1. Download `MachineLearningCVE.zip` from the official UNB CIC-IDS2017 page.
2. Place the extracted `.csv` files in `data/raw/`.
3. Validate, run EDA, and train:
   ```bash
   python scripts/validate_dataset.py
   python scripts/run_eda.py
   python scripts/train_models.py
   ```

### Synthetic Demonstration Mode

If CIC-IDS2017 CSVs are unavailable locally, generate a clearly-labeled synthetic demonstration dataset for testing the pipeline, API, and UI:

```bash
python scripts/generate_demo_data.py
python scripts/train_models.py
```

> **Note**: Synthetic demonstration metrics verify code mechanics only and must never be reported as real CIC-IDS2017 research results. See [docs/DATASET.md](docs/DATASET.md).

---

## Dataset Preprocessing & Leakage Prevention Methodology

### Preprocessing (`backend/app/ml/data_loader.py` & `preprocessing.py`)
1. **Schema & Header Normalization**: Strips whitespace, normalizes column names to `snake_case`, and removes duplicate CIC-IDS2017 headers (e.g., duplicate `Fwd Header Length`).
2. **Label Normalization**: Maps raw CIC-IDS2017 labels (including corrupted UTF-8 dash artifacts in `Web Attack` rows) into canonical attack classes (`BENIGN`, `DoS`, `DDoS`, `PortScan`, `Brute Force`, `Botnet`, `Web Attack`, `Infiltration`).
3. **Missing & Infinite Values**: Converts `+Inf` / `-Inf` values into `NaN` so they are imputed safely using training-split medians rather than silently discarding large portions of traffic.
4. **Leakage Prevention**:
   - **Identifier Stripping**: Excludes `flow_id`, `source_ip`, `destination_ip`, `source_port`, `timestamp`, and label columns from model features.
   - **Pre-Split Deduplication**: Deduplicates exact feature vectors prior to splitting so identical flows cannot appear in both training and test partitions.
   - **Train-Only Transformations**: `SimpleImputer(strategy="median")`, `RobustScaler`, and `feature_schema` statistics are fit strictly on `X_train`.
   - **Partition Strategy**: Uses chronological (time-aware) splitting when multi-period timestamps are available; otherwise uses group-aware rounded fingerprint splitting or stratified splitting with limitations explicitly recorded in `model_metadata.json`.

---

## Model Training, Comparison & Evaluation

### Candidate Comparison & Selection
SENTINEL trains and compares **Logistic Regression**, **Random Forest**, and **XGBoost** (`tree_method="hist"`) on the validation split using an imbalance-aware composite criterion rather than raw accuracy:

$$\text{Selection Score} = 0.50 \times \text{Macro F1} + 0.30 \times \text{Recall} + 0.20 \times (1 - \text{FPR})$$

The final winning pipeline is evaluated **once** on the held-out test split for Accuracy, Precision, Recall, Macro F1, Weighted F1, Per-Class metrics, Confusion Matrix, False Positive Rate (FPR), False Negative Rate (FNR), ROC-AUC, and PR-AUC.

### Genuine Evaluation Metrics & Confusion Matrices Status
- **Real CIC-IDS2017 Benchmark Status**: Real CIC-IDS2017 CSVs are **not** bundled in this repository because the official UNB CIC download portal (`http://cicresearch.ca/CICDataset/CIC-IDS-2017/`) requires manual registration. Therefore, genuine real-world CIC-IDS2017 evaluation metrics and confusion matrices are generated locally only after placing the downloaded CSVs into `data/raw/` and running `python scripts/train_models.py`.
- **Demonstration Mode**: Running `scripts/generate_demo_data.py` creates synthetic flows (`data/sample/demo_cicids_flows.csv`) strictly for functional API/UI testing. Synthetic demonstration runs produce separate metadata marked `is_synthetic_demo: true` and are never presented as real research benchmarks.
- **Generated Artifacts**: Confusion matrix plots (`*_confusion_matrix.png`), ROC/PR curves (`*_roc_curve.png`, `*_pr_curve.png`), model comparison tables (`reports/model_metrics/*_model_comparison.csv`), and SHAP summary plots (`*_shap_summary.png`) are written to `reports/figures/` and `reports/model_metrics/`.

### SHAP Explainability
- Uses `shap.TreeExplainer` for Random Forest and XGBoost, and `shap.LinearExplainer` for Logistic Regression.
- Computes cached global feature importance summaries and on-demand per-record signed feature contributions.
- Falls back transparently to normalized intrinsic feature weights (`is_shap: false`) if SHAP is unavailable. Feature attributions explain model behavior, not causal network security root causes.

---

## Dashboard Pages & Screenshots

> **Screenshots**: Start the backend and frontend locally (commands below) and capture screenshots of each SOC view if preparing a portfolio showcase. All 7 routes are implemented and verified in the Next.js production build:

1. **Overview (`/`)**: Total flows, malicious vs benign counts, detection rate, threat distribution chart, activity timeline, model health, and data source indicator.
2. **Manual Flow Analysis (`/analyze`)**: Schema-driven flow feature form with presets, validation, risk badge, class probabilities, and on-demand SHAP explanation.
3. **Batch CSV Analysis (`/batch`)**: Drag-and-drop CSV upload, validation, benign/malicious summary, attack chart, and downloadable CSV results.
4. **Threat Intelligence (`/threats`)**: Category frequency breakdown, test-set FPR/FNR rates, search/category/date filters, and paginated audit log.
5. **Model Performance (`/models`)**: Candidate model comparison table/chart, confusion matrix, ROC/PR curves, ROC-AUC/PR-AUC metrics, and split metadata.
6. **Explainable AI (`/explainability`)**: Global SHAP importance, summary chart, and interactive per-record explanation inspector.
7. **System & About (`/settings`)**: Live API/DB status, dataset provenance, OpenAPI link, and operational limitations.

---

## Installation & Local Setup

### 1. Backend Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt

# Generate demo dataset (or place CIC-IDS2017 CSVs in data/raw/) and train models
python scripts/generate_demo_data.py
python scripts/train_models.py

# Start FastAPI server (SQLite initializes automatically)
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` for the dashboard and `http://localhost:8000/docs` for interactive OpenAPI documentation.

### 3. Docker Setup

```bash
cp .env.example .env
docker compose up --build
```

---

## API & Deployment

- **REST API Reference**: See [docs/API.md](docs/API.md) for all endpoints (`/health`, `/api/v1/models`, `/api/v1/predict`, `/api/v1/predict/batch`, `/api/v1/analytics/*`, `/api/v1/predictions/*`, `/api/v1/explanations/global`).
- **Cloud Deployment**: See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for Render (FastAPI + managed PostgreSQL) and Vercel (Next.js) setup.

---

## Testing & Quality Checks

```bash
# Backend unit & integration tests + Ruff linter
cd backend
pytest -v
ruff check .

# Frontend tests, lint, typecheck, and production build
cd frontend
npm test
npm run lint
npm run typecheck
npm run build
```

---

## Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System & request lifecycle diagrams
- [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md) — Training, leakage prevention, selection, and SHAP
- [docs/API.md](docs/API.md) — REST endpoints and payload examples
- [docs/DATASET.md](docs/DATASET.md) — CIC-IDS2017 preparation and demo mode rules
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Docker Compose, Render, and Vercel instructions
- [docs/SECURITY.md](docs/SECURITY.md) — Defensive scope, hardening, and limitations
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) — Developer workflow and standards

---

## Limitations & Future Improvements

- **Portfolio Demo Scope**: Unauthenticated API; add OAuth2/JWT + RBAC and TLS before production deployment.
- **Offline Flow Analysis**: Analyzes tabular flow records and CSV batches rather than live packet capture.
- **Future Work**: Calibration curves (Platt/isotonic scaling), drift monitoring across CIC-IDS2017 days, and background Redis/Celery workers for multi-million-row batch jobs.

## License

Licensed under the [MIT License](LICENSE). CIC-IDS2017 dataset remains subject to the terms of the Canadian Institute for Cybersecurity (UNB).
