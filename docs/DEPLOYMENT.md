# Deployment Guide

This guide covers containerized deployment with Docker Compose as well as managed cloud deployment (Render / Railway for FastAPI + PostgreSQL, Vercel for Next.js).

> **Important**: SENTINEL is an unauthenticated defensive cybersecurity analytics demo. Do not expose it publicly to sensitive production network telemetry without adding authentication, TLS, and network access controls.

## 1. Local Docker Compose Deployment

### Prerequisites
- Docker Engine & Docker Compose v2+
- Trained model artifacts in `models/` (run `python scripts/generate_demo_data.py && python scripts/train_models.py`, or train on real CIC-IDS2017 CSVs first)

### Steps

```bash
cp .env.example .env
docker compose up --build
```

Services started:
- `db`: PostgreSQL 16 (`sentinel-db`)
- `backend`: FastAPI + Uvicorn on port `8000`
- `frontend`: Next.js standalone production server on port `3000`

Verify health:
```bash
curl http://localhost:8000/health
```

## 2. Cloud Deployment (Render + Vercel + Managed PostgreSQL)

### Backend & PostgreSQL (Render Example)
1. Provision a managed PostgreSQL instance and note its connection string (convert `postgres://` to `postgresql+psycopg://` for SQLAlchemy + psycopg3).
2. Create a Web Service pointing to this repository using `backend/Dockerfile` (or root build command `pip install -r backend/requirements.txt` and start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with working directory `backend`).
3. Configure environment variables:
   - `APP_ENV=production`
   - `DATABASE_URL=postgresql+psycopg://<user>:<pass>@<host>:<port>/<db>`
   - `CORS_ORIGINS=https://<your-vercel-domain>.vercel.app`
   - `MODEL_DIR=/app/models` (ensure trained artifacts are built during image creation or mounted on persistent disk)
   - `MAX_UPLOAD_SIZE_MB=25`
4. Verify `/health` returns `"database_healthy": true`.

### Frontend (Vercel)
1. Import the repository in Vercel with Root Directory set to `frontend`.
2. Set Environment Variable:
   - `NEXT_PUBLIC_API_URL=https://<your-render-backend>.onrender.com`
3. Deploy. No localhost URLs are hardcoded in the frontend; all requests resolve `NEXT_PUBLIC_API_URL`.
