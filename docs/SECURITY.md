# Security & Responsible Use Policy

## Defensive Cybersecurity Scope

SENTINEL is strictly a **defensive** machine learning intrusion analytics tool. It analyzes tabular flow statistics (packet counts, byte rates, inter-arrival times, TCP flag counts) to classify traffic and explain model decisions. It does **not** perform packet sniffing, active scanning, exploitation, or offensive operations.

## Implemented Safeguards

1. **Input Validation**: Single-record JSON payloads are strictly validated against the active model's `feature_schema` (rejecting missing features, unexpected keys, booleans, `NaN`, and `Inf` with HTTP 422).
2. **CSV Upload Hardening**:
   - Rejects non-`.csv` extensions and empty payloads.
   - Enforces configurable upload size limits (`MAX_UPLOAD_SIZE_MB=25`) and row limits (`MAX_BATCH_ROWS=50000`).
   - Uploaded files are parsed in memory and never executed or written to executable paths.
3. **Path Traversal Protection**: Static report figure serving validates filenames with a strict regex and resolves paths inside `reports/figures/`.
4. **SQL Injection Prevention**: All database queries use parameterized SQLAlchemy ORM expressions.
5. **Safe Error Responses**: Unhandled exceptions return generic HTTP 500 JSON without internal stack traces, secrets, or filesystem paths.
6. **Model Artifact Integrity**: Only trusted `.joblib` artifacts inside the configured `MODEL_DIR` are loaded at startup. Never load `.joblib` / pickle artifacts from untrusted external sources.
7. **CORS Restriction**: Allowed origins are explicitly configured via `CORS_ORIGINS`.

## Known Security Limitations

- **Unauthenticated Demo**: By design for a portfolio demonstration, endpoints do not require user authentication or RBAC.
- **Not Hardened for Sensitive Production Data**: Before ingesting real enterprise network telemetry, place the service behind an authenticated API gateway / reverse proxy with TLS, rate limiting, and audit access controls.
