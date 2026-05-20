CONDA_ENV := py310_pt
CONDA_RUN := conda run --no-capture-output -n $(CONDA_ENV)

.PHONY: dev backend frontend install install-api install-frontend

## Run backend + frontend dev servers together
dev:
	$(MAKE) -j2 backend frontend

## FastAPI dev server (http://127.0.0.1:8000, docs at /docs)
backend:
	cd backend && $(CONDA_RUN) uvicorn api.main:app \
		--reload --reload-dir api --host 127.0.0.1 --port 8000

## Vite dev server (http://localhost:5173)
frontend:
	cd frontend && npm run dev

## Install all dependencies
install: install-api install-frontend

install-api:
	cd backend && $(CONDA_RUN) pip install -r requirements-api.txt

install-frontend:
	cd frontend && npm install
