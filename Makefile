.PHONY: help setup-backend setup-frontend generate-demo validate-data eda train evaluate run-backend run-frontend test lint docker-up docker-down

PYTHON := python
NPM := npm.cmd

help:
	@echo "SENTINEL Makefile Targets:"
	@echo "  setup-backend   Install backend dependencies"
	@echo "  setup-frontend  Install frontend dependencies"
	@echo "  generate-demo   Generate synthetic demonstration dataset & train demo model"
	@echo "  validate-data   Validate dataset in data/raw or data/sample"
	@echo "  eda             Run Exploratory Data Analysis and save figures"
	@echo "  train           Train ML models (Logistic Regression, Random Forest, XGBoost)"
	@echo "  run-backend     Start FastAPI backend server"
	@echo "  run-frontend    Start Next.js frontend dev server"
	@echo "  test            Run backend and frontend tests"
	@echo "  lint            Run Ruff, ESLint, and TypeScript checks"
	@echo "  docker-up       Build and start services with Docker Compose"
	@echo "  docker-down     Stop Docker Compose services"

setup-backend:
	$(PYTHON) -m pip install -r backend/requirements.txt

setup-frontend:
	cd frontend && $(NPM) install

generate-demo:
	$(PYTHON) scripts/generate_demo_data.py

validate-data:
	$(PYTHON) scripts/validate_dataset.py

eda:
	$(PYTHON) scripts/run_eda.py

train:
	$(PYTHON) scripts/train_models.py

run-backend:
	cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
	cd frontend && $(NPM) run dev

test:
	cd backend && pytest -v
	cd frontend && $(NPM) test

lint:
	cd backend && ruff check .
	cd frontend && $(NPM) run lint && npx tsc --noEmit

docker-up:
	docker compose up --build

docker-down:
	docker compose down
