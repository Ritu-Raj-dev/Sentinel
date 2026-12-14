# SENTINEL Architecture

SENTINEL separates offline machine learning workflows, real-time API inference, persistent telemetry storage, and the SOC analytics frontend into clean, independently testable boundaries.

## Overall System Architecture

```mermaid
flowchart LR
    CSV["CIC-IDS2017 / Demo CSVs"] --> Ingest["Data Loader & Validator"]
    Ingest --> EDA["EDA & Figures (reports/)"]
    Ingest --> Train["Train & Compare (LR, RF, XGB)"]
    Train --> Registry["Model Registry (models/*.joblib)"]

    User["SOC Analyst (Next.js UI)"] -->|REST JSON / CSV| API["FastAPI Backend"]
    API -->|Startup Load| Registry
    API --> PredictSvc["Prediction Service"]
    API --> ExplainSvc["SHAP Explanation Service"]
    API --> AnalyticsSvc["Analytics Service"]

    PredictSvc --> DB[("SQLite / PostgreSQL")]
    ExplainSvc --> DB
    AnalyticsSvc --> DB
```

## Single Prediction Lifecycle

```mermaid
sequenceDiagram
    participant UI as Next.js Flow Analysis
    participant API as FastAPI /api/v1/predict
    participant Val as Feature Schema Validator
    participant ML as Loaded Joblib Pipeline
    participant SHAP as SHAP Explainer
    participant DB as SQLAlchemy DB

    UI->>API: POST /api/v1/predict (features, mode, include_explanation)
    API->>Val: Normalize & validate against model feature_schema
    Val-->>API: Clean DataFrame or HTTP 422
    API->>ML: predict() & predict_proba()
    ML-->>API: Label, probabilities, confidence, risk_level
    opt include_explanation == true
        API->>SHAP: TreeExplainer / LinearExplainer
        SHAP-->>API: Top signed feature attributions (or fallback)
    end
    API->>DB: Persist PredictionRecord
    API-->>UI: SinglePredictionResponse (JSON)
```

## Batch CSV Analysis Lifecycle

```mermaid
flowchart TD
    Upload["CSV Upload (POST /api/v1/predict/batch)"] --> Check{"Valid .csv & <= 25MB?"}
    Check -->|No| Err400["HTTP 400 / 413"]
    Check -->|Yes| Parse["Parse CSV & Normalize Headers"]
    Parse --> SizeCheck{"Rows > 3000?"}
    SizeCheck -->|No| ThreadPool["Vectorized Inference in Threadpool"]
    SizeCheck -->|Yes| BgTask["Queue BackgroundTasks Worker (status=processing)"]
    ThreadPool --> SaveDB["Bulk Save PredictionRecords & Update BatchAnalysisJob"]
    BgTask --> SaveDB
    SaveDB --> Download["Export CSV (/api/v1/predict/batch/{job_id}/download)"]
```

## Key Design Decisions

1. **Startup Model Loading**: Models are loaded once during FastAPI `lifespan` into `app.state.model_registry`. Requests never reload `.joblib` bundles from disk.
2. **Database-Backed Analytics**: Overview KPIs, distributions, trends, and paginated audit logs query SQLAlchemy directly (`sqlite` locally, `postgresql+psycopg` in production/Docker) rather than mutable in-memory globals.
3. **Graceful Model-Unavailable Mode**: If `models/` contains no artifacts, `/health` reports `"status": "degraded"` and inference endpoints return HTTP `503` instead of crashing or returning fake predictions.
4. **Leakage-Safe Feature Engineering**: Imputation and scaling fit strictly on training partitions and are serialized inside the scikit-learn `Pipeline`.
