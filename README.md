# Telco Customer Churn Prediction API & Gradio UI

## Purpose
Build and ship a full machine-learning solution for predicting customer churn in a telecom setting—from data preparation and modeling to a REST API and interactive web UI ready for cloud deployment.

## Problem solved & benefits
- **Faster decisions:** Predicts which customers are likely to churn from 18 demographic, service, and billing attributes so teams can act before they leave.
- **Operationalized ML:** Model is accessible via a REST API and a browser UI; anyone can test predictions without opening notebooks.
- **Repeatable delivery:** GitHub Actions and SSH-based deployment allow updates to be pulled and restarted consistently without requiring Docker.
- **Self-contained startup training:** Trains the model in memory at application startup from your configured CSV (`DATA_PATH`), avoiding external pre-saved model artifact mismatches.

## What I built
- **Data & Modeling:** Feature preparation and **LightGBM** classifier trained in memory from historical telecom customer records (`src/serving/inference.py`).
- **Inference service:** **FastAPI** application (`src/app/main.py`) exposing `POST /predict` (validated with Pydantic `CustomerData`), `GET /` health check, and `GET /docs` interactive API docs.
- **Web UI:** **Gradio** interface (`gr.Interface`) mounted directly on FastAPI at `/ui` (`gr.mount_gradio_app(app, demo, path="/ui")`) for quick manual testing.
- **Runtime entrypoint:** Uvicorn serving `src.app.main:app` on port `8000`.
- **CI/CD:** GitHub Actions workflow using SSH key authentication to pull repository changes and restart the Uvicorn process on the target server.

## Deployment flow (high-level)
- Push changes to `main` on GitHub (`ayush143/Telco-Customer-Churn-ML-model`).
- GitHub Actions connects over SSH to the host server and pulls the latest code.
- The server environment ensures `DATA_PATH` is set and restarts the Uvicorn process serving `src.app.main:app` on port `8000`.
- Users or API clients hit `GET /` for health checks, `POST /predict` for JSON predictions, or `/ui` for the Gradio interface.

## Roadblocks & how we solved them

### Gradio UI fails to load in the browser even when `/` and `/docs` work
- **Cause:** Mount path / trailing-slash behavior (`path="/ui"` vs. `/ui/`) or version/theme argument mismatches when mounting Gradio inside FastAPI (`gr.mount_gradio_app`).
- **Fixes:** Removed conflicting theme arguments from `gr.Interface(...)`, aligned the mount path (`path="/ui"`), and verified `/ui` alongside `/` (`{"status":"ok"}`) and `/docs`.


### Dataset path differences across environments
- **Cause:** In-memory training at startup expects the telecom CSV dataset to be reachable from the current working directory or configured path.
- **Fixes:** Parameterized the dataset location via `DATA_PATH` so local runs and server deployments point cleanly to the CSV file.
