# Auto EDA Studio

A modular Streamlit application for automated exploratory data analysis, PyTorch anomaly detection, scikit-learn clustering and optional OpenAI insights.

## Features

- CSV, XLSX and XLS ingestion; dataset preview and validation.
- Descriptive statistics, correlation, IQR outliers, distribution analysis and missing values.
- PyTorch autoencoder reconstruction errors and K-means clustering.
- Optional AI recommendations from aggregate metrics only, with explicit consent.
- CSV statistics export, Docker, development container and CI tests.

## Architecture

```mermaid
flowchart TD
    A[Streamlit app] --> B[Ingestion and validation]
    B --> C[EDA pipeline]
    C --> D[Statistics and quality]
    C --> E[Optional ML preprocessing]
    E --> F[PyTorch autoencoder]
    E --> G[K-means]
    D --> H[Dashboard and export]
    F --> H
    G --> H
    D --> I[Optional OpenAI insights]
    I --> H
```

## Project structure

```text
app.py                    # Entry point and session orchestration
eda/
  pipeline.py             # Coordinates analysis
  statistics.py           # Descriptive statistics and correlations
  quality.py              # Completeness, duplicates and outliers
ml/
  models.py               # Autoencoder network
  preprocessing.py        # Median imputation and standardization
  anomaly.py              # Mini-batch training and anomaly scores
  clustering.py           # K-means and cluster metrics
services/
  ingestion.py            # File parsing and validation
  insights.py             # Optional OpenAI client
ui/
  charts.py               # Interactive Plotly charts
  reports.py              # Dashboard report components
data/sample.csv           # Synthetic demonstration data
docs/screenshots/         # Generated report previews
tests/test_pipeline.py    # Automated core tests
.streamlit/config.toml    # Streamlit settings
.devcontainer/            # VS Code development environment
.github/workflows/ci.yml  # CI checks
Dockerfile                # Container deployment
```

## Run locally (Windows PowerShell)

Requires Python 3.11 or 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Select the sample dataset or upload a file (uncheck sample mode for uploads), optionally enable ML, then click **Run analysis**.

## Report previews

These images are generated from the included synthetic dataset using the analysis results; they are **not live Streamlit screenshots**. The actual dashboard uses interactive Plotly charts.

### 1. Dataset overview

<img width="1192" height="376" alt="summary (1)" src="https://github.com/user-attachments/assets/82778f87-33dd-49a0-8852-f42d9861203e" />

The overview shows the dataset dimensions, missing cells and completeness.

### 2. Numerical distribution
<img width="1350" height="600" alt="distribution (1)" src="https://github.com/user-attachments/assets/965339fe-fdc9-47e0-aa06-bee9d35266b3" />



A histogram reveals the spread and concentration of sales values. The dashboard also provides box plots.

### 3. Data quality

<img width="1350" height="600" alt="quality" src="https://github.com/user-attachments/assets/a1aea8d6-f167-45d7-8f74-2e526fffdbd9" />



Missing-value counts help identify columns requiring cleaning before modeling.

To capture actual UI screenshots, run the app, analyze the sample dataset, open each tab and use Windows Snipping Tool (Win+Shift+S). Save the images in `docs/screenshots/` and update the Markdown links above.

## Machine learning methodology

Numerical columns that are entirely missing or constant are excluded from ML. Remaining missing values are median-imputed and features standardized. The CPU autoencoder trains for 30 epochs in batches of 512. Reconstruction errors above the 90th percentile are flagged; this is a relative heuristic, not a validated fraud detector. K-means uses up to three clusters and reports inertia and membership counts. Both models are exploratory and fit the uploaded dataset, not evaluated predictive models.

## Optional AI insights

Copy `.env.example` to `.env`, set `OPENAI_API_KEY` and optionally change `OPENAI_MODEL`. In the AI insights tab, approve aggregate metric sharing and click Generate AI insights. No key is required for local EDA. API usage may incur charges. Never commit `.env`. AI output is advisory and should be verified.

## Tests and deployment

```bash
pip install -r requirements-dev.txt
python -m pytest -q
docker build -t auto-eda .
docker run --rm -p 8501:8501 auto-eda
```

For optional AI in Docker, add `--env-file .env` before the image name. GitHub Actions runs compilation and tests on pushes and pull requests.

## Production considerations

This is a production-oriented starter, not a certified production deployment. Uploads are processed in memory; limits are 20 MB, 100,000 rows and 100 columns, with ML limited to 10,000 rows. Use trusted datasets: compressed Excel files can expand substantially. Before public deployment add authentication, TLS, rate limiting, resource quotas, monitoring, dependency locking and security review. The app does not implement supervised prediction: the unused predictive network in the original code was removed. CPU training replaces the original automatic GPU selection for portability. OpenAI integration and live Streamlit rendering have not been verified in the build environment. Core tests passed locally; Docker and CI are provided but not executed here.
