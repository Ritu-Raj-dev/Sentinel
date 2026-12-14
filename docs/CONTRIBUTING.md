# Contributing to SENTINEL

## Development Workflow

1. Create a Python virtual environment and install backend dependencies:
   ```bash
   python -m venv .venv
   pip install -r backend/requirements.txt
   ```
2. Install frontend dependencies:
   ```bash
   cd frontend && npm install
   ```
3. Run quality checks before opening a pull request:
   - Backend lint & tests:
     ```bash
     cd backend
     ruff check .
     pytest -v
     ```
   - Frontend lint, typecheck, tests & build:
     ```bash
     cd frontend
     npm run lint
     npm run typecheck
     npm test
     npm run build
     ```

## Coding Standards

- Keep ML preprocessing leakage-free (never fit scalers/imputers on validation or test data).
- Never fabricate model metrics or commit large datasets, `.joblib` binaries, or `.env` secrets.
- Add unit or integration tests for any new API endpoint, ML transformation, or UI workflow.
