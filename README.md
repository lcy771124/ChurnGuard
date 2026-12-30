# ChurnGuard

**Telecom customer churn prediction and retention planning · v1.0.0**  
SWE402 Data Mining · CYS2409022

ChurnGuard estimates a subscriber's churn risk, explains the prediction and retrieves relevant support documents. A retention agent combines these results into a suggested next step and can save a report for staff review.

- **Run the application** with the [published images](#quick-start) or [build from source](#build-from-source).
- **Review the analysis** in the [executed notebook](notebooks/CYS2409022_ChurnGuard_Data_Mining.ipynb) or [reproduce the model](#reproduce-the-model).
- **Inspect the evidence** in the [verification reports](reports/07_Reproducibility/).

## Quick start

Use PowerShell from the extracted project root, the directory containing `deployment`, `backend` and `notebooks`. The release was tested on Windows with Docker Desktop running Linux/AMD64 containers and Docker Compose. The published application images target Linux/AMD64. Allow local ports 8000 and 8501. The published route requires no host Python installation.

### 1. Configure a local working copy

Keep the submission archive unchanged. In a working copy, create the local configuration once.

```powershell
Set-Location .\deployment\release
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Fill the four blank fields, save and close the editor. Use a password manager to generate three distinct random values, for example 64 hexadecimal characters each.

| Field | Value |
|---|---|
| `GROQ_API_KEY` | Your own Groq API key for hosted language generation |
| `MONGO_INITDB_ROOT_PASSWORD` | New MongoDB administrator password |
| `MONGO_PASSWORD` | Separate password for the application database user |
| `HISTORY_API_KEY` | Shared key used by the frontend and backend for history requests |

Keep `DOCKERHUB_USERNAME=lclaire` for the published images. Keep both database names set to `churnguard` to match the initialisation script and health check. The template specifies the primary and fallback Groq models, retrieval depth of 3 and confidence thresholds of 0.60 and 0.70.

Keep the local `.env` private and outside any submission ZIP. Use example profiles and omit personal identifiers. Requests may be recorded, and language generation uses a hosted service. A valid key, internet access and provider availability are required for live generation.

### 2. Launch the release

Run in `deployment/release`. To use locally built images instead, skip this block and follow [Build from source](#build-from-source).

```powershell
docker compose config --quiet
docker compose pull
docker compose up -d --wait --wait-timeout 240
docker compose ps
```

Compose starts MongoDB 8.0, then FastAPI, then Streamlit as their dependencies become healthy. Images are published at [lclaire/churnguard-backend](https://hub.docker.com/r/lclaire/churnguard-backend) and [lclaire/churnguard-frontend](https://hub.docker.com/r/lclaire/churnguard-frontend), both tagged `1.0.0`.

### 3. Check the services

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8501/_stcore/health
```

Expect `healthy`, XGBoost v1.0.0, 27 knowledge chunks and true values for `model_loaded`, `integrity_verified`, `database_ready` and `rag_ready`. Streamlit should return `ok`. These checks do not exercise the external LLM.

Open the [dashboard](http://127.0.0.1:8501) or [interactive API documentation](http://127.0.0.1:8000/docs).

## Try a retention case

1. Check the four dashboard counters. A newly initialised database starts at zero.
2. Select **Retention agent → Retention plan → Month-to-month plan**. Keep the example profile at 11 months and $84.80 per month.
3. Enable **Save a report if the evidence supports the plan** and run once with this instruction.

> Review this subscriber's risk of leaving and recommend a retention plan focused on alternatives to terminating their internet contract.

4. Inspect **Overview**, **SHAP**, **Sources** and **Run details**. The recorded example scored **65.86%** against a **34%** threshold and cited `DOC08_CH02`. Generated wording and retrieval results may vary. Confirm provider eligibility before suggesting an action.
5. Return to **Dashboard** and select **Refresh data**. In the verified run, predictions, Q&A, agent runs and saved reports each increased by one. Use **Activity history** to inspect records.

The dashboard counts repeated requests, API tests and internal agent calls. Its churn percentage is the share of prediction runs classified as churn. It does not measure observed subscriber departures.

## Build from source

Use a clean copy of the submitted files, Python 3.13.7 as tested, Docker with BuildKit and internet access for build dependencies. Complete configuration step 1 first. Start the following commands at the project root. Stop any other stack using ports 8000 and 8501.

```powershell
python .\deployment\build\build_images.py --verify-only
python .\deployment\build\build_images.py
```

The first command verifies the Dockerfiles, pinned requirements and 40 backend plus 9 frontend resources against [the build manifest](deployment/build/build_manifest.json). The second builds temporary contexts and tags the images locally. It permits build caching. The separate independent verification run disabled Docker layer caching and used timestamped verification tags.

The release Compose file references Docker Hub. To select the local tags, use the following override in the same PowerShell session. It writes a small YAML file to the Windows temporary directory. The separate project name isolates the data volumes.

```powershell
Set-Location .\deployment\release
$override = Join-Path $env:TEMP ("churnguard-" + [guid]::NewGuid() + ".yaml")
@'
services:
  backend:
    image: churnguard-backend:1.0.0
  frontend:
    image: churnguard-frontend:1.0.0
'@ | Set-Content -Path $override -Encoding ascii
$local = @('-p','churnguard-source','-f','compose.yaml','-f',$override)
docker compose @local config --images
docker pull mongo:8.0
docker compose @local up -d --pull never --no-build --wait --wait-timeout 240
docker compose @local images
```

Check that the two application names have no `lclaire/` prefix. Use the same health URLs as the published release. To stop this stack, run `docker compose @local stop` in the same session. In a new session, recreate the override and argument list before managing this project. The archived independent test used ports 8002 and 8503 to distinguish it from the release. The commands above retain the standard ports.

## Model and evaluation

The [raw dataset](data/raw/Telco-Customer-Churn.csv) contains 7,043 customer records. The [notebook](notebooks/CYS2409022_ChurnGuard_Data_Mining.ipynb) covers cleaning, exploratory analysis, correlations, K-means segmentation, supervised model comparison, tuning and evaluation.

The prediction pipeline takes 19 original attributes. [Feature engineering](src/feature_engineering.py) adds support, streaming and total service counts, automatic payment and average historical charge. Preprocessing converts the 24 inputs into 50 model features. XGBoost contributions support local SHAP explanations. A feature contribution explains the model score and does not establish causation.

A stratified split with seed 42 reserved 1,409 records for testing and 5,634 for training. Model selection used average precision across five folds and 60 search configurations. The operating threshold of 0.34 maximised F1 on training out-of-fold predictions. Mean validation average precision was 0.6699, with a standard deviation of 0.0224.

| Held-out metric | Value |
|---|---:|
| Accuracy | 0.7779 |
| Precision | 0.5619 |
| Recall | 0.7406 |
| F1 | 0.6390 |
| F2 | 0.6963 |
| ROC AUC | 0.8482 |
| Average precision | 0.6612 |

| Actual outcome | Predicted retained | Predicted churn |
|---|---:|---:|
| Retained | 819 | 216 |
| Churned | 97 | 277 |

The classifier flagged 277 of 374 actual churners and also flagged 216 retained customers. Review recommendations before outreach. The evaluation does not establish how many customers would stay after an intervention. See [model metadata](models/model_metadata.json) and the [feature schema](models/feature_schema.json).

## Architecture and API

Streamlit uses Plotly for visualisation and calls FastAPI at `http://backend:8000` inside Compose. FastAPI loads the model pipeline and searches a local Qdrant store using FastEmbed. The supplied knowledge base has 27 chunks from nine AT&T support documents. Retrieval uses 384-dimensional embeddings and cosine similarity. The [document registry](documents/metadata/document_registry.json) and [knowledge chunks](documents/chunks/knowledge_chunks.json) connect citations to the source material. The documents illustrate provider policies that may change.

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | API availability |
| GET | `/health` | Model, database and retrieval readiness |
| POST | `/predict` | Customer risk and local explanations |
| POST | `/qa` | Knowledge retrieval and grounded answers |
| POST | `/agent` | Retention workflow and optional report saving |
| GET | `/history/summary` | Authenticated activity totals |
| GET | `/history/{kind}` | Authenticated activity records by category |

Use [Swagger UI](http://127.0.0.1:8000/docs) for request schemas. The two history routes require authorisation. Keep the local deployment bound to loopback. MongoDB has no published host port.

## Reproduce the model

Run in a **separate working directory**. The notebook writes cleaned data, model artefacts and Python modules. Regenerated metadata includes a new timestamp, which changes its checksum and can invalidate the submitted build manifest. Keep the original build inputs intact.

From the submission root, create an isolated copy containing only the notebook, its requirements and raw input. These commands use the Windows Python launcher.

```powershell
$work = Join-Path $env:TEMP ("churnguard-notebook-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path "$work\notebooks","$work\data\raw" -Force | Out-Null
Copy-Item .\notebooks\CYS2409022_ChurnGuard_Data_Mining.ipynb "$work\notebooks"
Copy-Item .\notebooks\requirements.txt "$work\notebooks"
Copy-Item .\data\raw\Telco-Customer-Churn.csv "$work\data\raw"
Set-Location $work
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\notebooks\requirements.txt
Set-Location .\notebooks
..\.venv\Scripts\python.exe -m jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=1800 --output ChurnGuard_Reexecuted.ipynb CYS2409022_ChurnGuard_Data_Mining.ipynb
Get-FileHash ..\models\churn_model.joblib -Algorithm SHA256
```

The independent run executed all 149 code cells with zero error outputs in 340.53 seconds. The model SHA256 was `1f60c9d0b379c6efeffd05d8f70f6d6278926948c7998d1baab07f78d2bd79f6`. Both models produced identical probabilities and classifications across all 7,043 records in that environment. This measures reproducibility. Predictive performance is reported separately on the held-out test set. Binary identity may vary across platforms or software versions.

## Test the prediction API

Start one application stack on port 8000. From a working copy of the project root, use a Python environment with the tested HTTP client.

```powershell
python -m pip install httpx==0.29.0
python -B .\tests\test_prediction_api.py
```

The [suite](tests/test_prediction_api.py) writes `reports/api_test_report.json` and replaces that output on subsequent runs. It exercises availability, configuration, high- and low-risk predictions, invalid inputs, service consistency, SHAP reconstruction and repeatability. The independent run passed 15/15 tests and added six prediction records. Run the dashboard example before testing if you want to see the empty state.

## Evidence and project files

| Location | Contents |
|---|---|
| [backend](backend/) · [frontend](frontend/) | FastAPI and Streamlit applications with separate pinned dependencies |
| [deployment](deployment/) | Build manifest, build script, Dockerfiles, release Compose configuration and MongoDB initialisation |
| [data](data/) · [documents](documents/) | Raw and cleaned data, embedding cache, vector store and knowledge sources |
| [models](models/) · [src](src/) | Fitted pipeline, metadata, schema, manifest and shared feature engineering |
| [notebooks](notebooks/) · [scripts](scripts/) · [tests](tests/) | Analysis, experiments and integration tests |
| [reports](reports/) | 25 archived files across seven categories, including [independent verification](reports/07_Reproducibility/) |

The optional experiment scripts have their own [requirements](scripts/requirements.txt). Some collect live documents, rebuild data or call running services. Review their inputs and output paths in a disposable copy before running them. The packaged retrieval resources are already prepared for the application.

See the [model comparison](reports/07_Reproducibility/model_reproducibility.json) and [independent API tests](reports/07_Reproducibility/independent_api_test_report.json). The [restart report](reports/07_Reproducibility/independent_persistence.json) records 19 passing checks. Ten database record IDs and counts were preserved, and the retention JSON file retained its SHA256 after stopping and starting the same containers.

## Operations and troubleshooting

Run release commands in `deployment/release`. For the source stack, include `@local` after `docker compose` in the session that defined it.

- **Pause and resume.** Use `docker compose stop` and then `docker compose up -d --wait --wait-timeout 240`. Named volumes retain database data, configuration and reports. Avoid `down -v` when retaining data.
- **Startup fails.** Check `docker compose ps -a` and `docker compose logs --tail 50 backend mongodb` locally. Redact private values before sharing output. Check port conflicts and all four required settings.
- **MongoDB authentication fails after editing .env.** Initialisation runs on an empty database volume. Restore the matching credentials for an existing deployment or use a separate project with fresh volumes.
- **Build verification fails.** Check the named file against a fresh extraction. Preserve the original line endings and packaged model resources.
- **Knowledge generation fails.** Check provider connectivity, key validity, quota and configured model availability. Retrieval readiness alone does not guarantee a live response.
