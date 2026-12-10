# AutoML

AutoML is a work-in-progress, data-centric machine learning application for supervised classification and regression. The current implementation focuses on dataset inspection, preprocessing, and experimentation with classical machine learning models.

## Current implementation

- Dataset ingestion and profiling for CSV files, including numeric, categorical and mixed-text columns. Class-labeled image ZIP ingestion is also implemented through handcrafted image feature extraction (including pixel-grid and HOG features), rather than deep learning.
- Dataset diagnostics for missing and invalid values, inconsistent types, class imbalance, duplicate or contradictory samples, and potential leakage.
- Configurable preprocessing pipelines with imputation, categorical encoding, scaling, outlier handling, feature engineering and feature selection. Dataset preprocessing versions can be applied, inspected, rolled back and exported through the API.
- Training-partition augmentation routines for minority oversampling, numerical jitter and image transformations.
- LangGraph-based experiment orchestration with typed tools, baseline evaluation, candidate selection, tuning, validation-based feedback and execution budgets. Provider adapters exist for Gemini, Groq, OpenAI and Anthropic.
- Classical estimator training and evaluation using scikit-learn and XGBoost, with Optuna-based tuning. The code includes held-out evaluation, model approval, prediction endpoints and reliability diagnostics.
- FastAPI backend, PostgreSQL/SQLAlchemy persistence, a background worker, and a React/TypeScript interface for dataset configuration, run monitoring, results and approved models.

## Run locally

Prerequisites: Docker and Docker Compose, plus an API key for the selected LLM provider when using live agent orchestration.

```bash
cp .env.example .env
```

Set `LLM_PROVIDER` and its corresponding API key in `.env`, then run:

```bash
docker compose up --build
```

Frontend: http://127.0.0.1:5173  
API documentation: http://127.0.0.1:8000/docs

## Repository structure

- `backend/app/` — API, agent, preprocessing and ML modules, services, database and worker.
- `backend/tests/` — backend unit and integration test code.
- `frontend/` — React application and component tests.
- `.github/workflows/ci.yml` — backend and frontend test/build workflow.

## Development status

This is an initial development snapshot, not a production-ready AutoML system. The presence of a module or endpoint does not establish its accuracy, reliability or completeness. Preprocessing decisions, model selection and inference behavior still require broader validation across datasets. Image classification currently uses extracted features; this is not a general deep-learning image training pipeline. Live provider behavior, end-to-end execution and benchmark results have not been independently verified for this snapshot.

The application is intended for local development; do not expose it publicly without adding appropriate authentication and data protection. Keep API keys in local configuration, not in Git.
