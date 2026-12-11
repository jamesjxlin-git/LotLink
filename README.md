# LotLink

LotLink is a dealership operations database with an analytics layer on top. It models the trade-in → quote → sale workflow and the service-concern review workflow in PostgreSQL, and adds two machine learning components: a recall-component classifier trained on public NHTSA recall text, and a retriever that surfaces prior service notes for the same vehicle. The analytics job also runs on Azure Machine Learning.

Built as the Part III project for CSCI-GA.2433 Database Systems at NYU by **James Lin, Emily Wang and Himanjal Sharma**.

![Reference architecture](figures/part3_reference_architecture.png)

## What's in here

| Area | Location |
|---|---|
| Team report (Word and PDF) | `LotLink_PartIII_Team_Report.docx`, `LotLink_PartIII_Team_Report.pdf` |
| PostgreSQL schema, load scripts, physical design, use-case queries, index benchmark | `sql/00_lotlink_schema.sql` … `sql/07_refresh_service_analytics.sql` |
| ML training, evaluation and benchmarking code | `code/` |
| Fitted models | `models/` |
| Model metrics, predictions and retrieval candidates | `outputs/` |
| Workflow and architecture diagrams | `figures/` (PNG), `workflow/` (Graphviz `.dot`, draw.io) |
| Azure ML job definitions | `cloud/` |
| Run scripts | `handoff/` |
| Data (synthetic operational records, NHTSA extract, unstructured notes and invoices) | `data/` |
| Live run evidence (PostgreSQL and Azure ML) | `evidence/` |
| Earlier project phases (proposal, Part II report, ERDs) | `review/` |

## Results

- **Recall-component classifier:** 923 NHTSA rows → 102 distinct campaigns (76 training, 26 holdout). The selected Linear SVM reaches 76.9% exploratory holdout accuracy (20/26) and macro-F1 0.668, against 0.476 for the logistic baseline. The holdout was examined during development, so treat it as exploratory rather than a fresh test.
- **Service-note retrieval:** 19 text notes; 5 same-vehicle queries return 6 source-linked candidates.
- **PostgreSQL:** all 675 operational records load, every verification check passes, and the seven use-case queries and the index benchmark run (verified on PostgreSQL 16.15; `docker-compose.yml` uses PostgreSQL 17).
- **Azure ML:** the cloud job reproduced all 26 holdout predictions exactly.
- `python code/audit_project.py` passes 26 of 26 offline checks.

## Running it

See [`QUICKSTART.md`](QUICKSTART.md) for full steps. In short:

```bash
# ML pipeline
python -m pip install -r requirements.txt
python code/train_evaluate.py --root .
python code/audit_project.py

# PostgreSQL (Docker, port 5433)
export LOTLINK_DB_PASSWORD='choose-a-local-demo-password'
bash handoff/01_RUN_POSTGRES.sh

# Azure ML (existing workspace and compute cluster)
AZ_RESOURCE_GROUP=YOUR_RG AZ_ML_WORKSPACE=YOUR_WS bash handoff/02_RUN_AZURE.sh
```

## Data note

All operational records (customers, vehicles, sales, service orders) are synthetic. The NHTSA recall text is real public data. Benchmark timings come from a synthetic 127,000-row table and are not production measurements.
