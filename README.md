# LotLink

**A dealership data platform that rebuilds each vehicle's and customer's full history across separately run locations. It's built on PostgreSQL, with text-analytics models running on Azure Machine Learning.**

![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%7C%2017-336791?logo=postgresql&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Azure ML](https://img.shields.io/badge/Azure-Machine%20Learning-0078D4?logo=microsoftazure&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

## The problem

Picture a small dealership group. A customer buys a car in Queens, has it serviced in Brooklyn and later trades it in at Jersey City. Each lot's system records its own transactions correctly, but no single system sees the whole story. A service advisor can't tell that today's concern is the third time this car has come in for the same issue. A salesperson can't easily tell whether a trade-in has open recall exposure.

LotLink sits above the lots' existing systems rather than replacing them. It gives every vehicle one canonical identity, keeps each lot's original customer records instead of merging them destructively, and connects inventory stays, transfers, sales, trade-ins, service visits, recalls and supporting documents into one history you can trace back to its sources.

## Highlights

- **Normalized 13-table schema** (112 attributes, 25 foreign keys) enforcing 15 business rules. Every record keeps its source system and every document keeps its SHA-256 hash.
- **Physical design with a measured payoff.** A composite index cut a same-vehicle history lookup from **8.567 ms to 0.043 ms** and from 960 buffer pages to 21 on a 127,000-row benchmark table.
- **Two ML components linked back to source documents.** A TF-IDF retriever surfaces earlier technician notes for the same vehicle across lots, and a Linear SVM classifies real NHTSA recall text by component system. It was chosen from 16 configurations and reached **76.9% accuracy and 0.668 macro-F1** against 0.476 for the baseline.
- **Reproducible end to end.** The database was deployed and verified on a live PostgreSQL server, and the Azure ML batch job reproduced **all 26 holdout predictions exactly**. An offline audit passes **26/26** data, label and lineage checks.
- **Model output kept away from source data.** Predictions live in a separate `lotlink_analytics` schema with a model version and review status, so a suggestion can never pass for a real dealership event.

## Architecture

![LotLink reference architecture](figures/part3_reference_architecture.png)

The platform has six layers: source systems → ingestion and validation (106 checks) → storage → analytics and ML → access services → users. Governance spans all of them.

- **Azure Blob Storage** (private) holds raw exports, technician notes, invoices and external reference data.
- **PostgreSQL** is the operational data store for validated relational facts. It also keeps a path and hash index pointing to every file in the lake.
- **`lotlink_analytics` schema** holds model outputs, each versioned and carrying a review status.
- **Azure Machine Learning** runs the trained models as a batch analytics job.

## Data model and physical design

The 13 operational tables are `dealerships`, `source_systems`, `customers`, `customer_source_records`, `vehicles`, `inventory_records`, `vehicle_transfers`, `sales`, `trade_ins`, `service_orders`, `documents`, `recall_campaigns` and `vehicle_recall_matches`. Vehicle identity is kept separate from each inventory stay and each transaction, so a car can leave a lot, come back as a trade-in and still have one continuous history.

| Technique | What we did | Why |
|---|---|---|
| Composite B-tree indexes | `service_orders(vehicle_id, opened_on)`, `inventory_records(dealership_id, arrival_date)`, `sales(customer_id, sale_date)`, `vehicle_transfers(vehicle_id, transfer_date)` | These match the most common history lookups and return rows already in date order |
| Partial unique indexes | At most one open inventory stay per vehicle; at most one live sale per stay | Enforces business rules that a plain UNIQUE constraint can't express |
| CHECK constraints | Each document belongs to exactly one sale, service order or vehicle; status and date checks | Clear ownership for every file in the lake |
| Materialized view | Days in stock per lot and stay | Saves recomputing a common analytics query |
| Partitioning / CLUSTER | **Not adopted** | Not worth the maintenance at this scale; to revisit once real workload data exists |

### Index benchmark (live, PostgreSQL 16.15)

The 20 most recent service visits for one vehicle, run with `EXPLAIN (ANALYZE, BUFFERS)` on a synthetic 127,000-row expansion of the service-order table:

| | Before index | After `(vehicle_id, opened_on)` index |
|---|---|---|
| Plan | Sequential scan + top-N sort | Index scan |
| Rows read | 127,000 | 20 |
| Buffer pages | 960 | 21 |
| Execution time | 8.567 ms | **0.043 ms** |

The table is synthetic, so these timings show the change in access path rather than production latency.

### Use-case queries

The seven queries in `sql/04_use_case_queries.sql` cover a vehicle's 12-event history across all three lots, inventory aging by lot, finding a technician note's Azure path and hash, earlier visits with the same concern, stored model predictions, pending note suggestions, and suggestions that cross lots.

## Workflows

The schema supports two dealership workflows, each modeled as a UML activity diagram that marks the business rules it enforces:

| Purchase quote with trade-in | Repeat service concern across lots |
|---|---|
| ![Trade-in quote to sale workflow](figures/trade_in_quote_to_sale_workflow.png) | ![Service concern review workflow](figures/service_concern_review_workflow.png) |
| Matches the customer across lots, checks the vehicle's open stay and recall status, reuses the trade-in's VIN history, and records the sale only after the customer accepts and a manager approves | Pulls the vehicle's service history from every lot, verifies note hashes in Azure, and ranks earlier notes with Model A. The advisor makes the call |

## Machine learning

### Model A: retrieving earlier technician notes

A word unigram/bigram TF-IDF model with cosine similarity ranks earlier notes for the same vehicle. Candidates are filtered **before** ranking to the same `vehicle_id` and strictly earlier visit dates, so neither another car's notes nor a future visit can show up as "history." Each suggestion carries the earlier service order, the lot, and the note's blob path, so the advisor can open the actual document rather than trust a score.

In the original scenario, a Jersey City visit on 2026-01-15 retrieves the Brooklyn note from 2025-10-04 (similarity 0.317). Across 5 queries, 6 source-linked candidates come back, and 3 top matches cross lot boundaries.

*Honest caveat:* a simple Jaccard token-overlap baseline performed about as well on these short, formulaic synthetic notes. That shows a working pipeline you can audit, not a proven gain from TF-IDF.

### Model B: classifying recall text by component system

The data is **923 real NHTSA recall rows, deduplicated to 102 distinct campaigns** before splitting. Without that step, the same defect description could appear in both training and test data. Each campaign is labeled with one of five component classes (powertrain/fuel, occupant safety, equipment/body/visibility, chassis/brakes, electronics/assistance).

- **Search:** 16 configurations covering word and character TF-IDF with logistic regression, Linear SVM, Complement Naive Bayes, XGBoost and SVD variants, on defect text alone or on defect + consequence + remedy text.
- **Selection:** repeated stratified 5-fold CV (3 repeats) on the 76 training campaigns, ranked by **macro-F1**, because two classes have only 13 campaigns each.
- **Winner:** word + character TF-IDF Linear SVM, with CV macro-F1 of 0.682 ± 0.112.

| 26-campaign holdout | Linear SVM | Logistic baseline | Majority class |
|---|---|---|---|
| Accuracy | **76.9%** (20/26) | 57.7% | 34.6% |
| Macro-F1 | **0.668** | 0.476 | 0.103 |
| Weighted-F1 | **0.753** | 0.536 | 0.178 |

<p>
  <img src="figures/recall_cv_model_comparison.png" alt="Cross-validation model comparison" width="49%">
  <img src="figures/recall_confusion_matrix.png" alt="Holdout confusion matrix" width="49%">
</p>

The holdout was looked at during development, so these results are exploratory rather than a clean test. The SVM's CV lead over balanced logistic regression (0.682 vs 0.634) is also within the fold-to-fold spread. The electronics/assistance class scored F1 = 0.0 because it had only 3 holdout examples, so its predictions are sent to manual review and it's the first target for more labeled data.

## Cloud execution

The Azure ML batch job (`cloud/azure_ml_job_fast.yml`, `code/run_cloud_analytics.py`) loads the saved models, recomputes the classification metrics, runs the date-filtered note retrieval and exports CSV/JSON ready to load into the analytics schema. It ran on a Standard_DS3_v2 CPU cluster in 2 min 25 s. **All 26 predictions and all 6 retrieval candidates matched the local run exactly.** The logs and downloaded outputs are in `evidence/azure_20261203T064359Z/`.

## Governance by design

- **Lineage:** every record keeps its `source_system_id`, and every file keeps its SHA-256 hash.
- **Identity:** customers are never merged automatically. Uncertain matches stay `PENDING_REVIEW` for a data steward.
- **Recall safety:** a year/make/model match stays `POTENTIAL` until a VIN-level check confirms it.
- **People decide:** each model output is a suggestion that a named person accepts or rejects, and that decision is recorded.

## Repository layout

```
sql/        Schema DDL, data load, physical extensions, use-case queries, benchmark, verification
code/       Training, evaluation, benchmarking, cloud job, audit and evidence checks
models/     Fitted model artifacts (.joblib)
outputs/    Metrics, predictions, retrieval candidates
data/       Synthetic operational CSVs, NHTSA extract, technician notes, invoices
cloud/      Azure ML job definitions and environments
handoff/    One-step run scripts for PostgreSQL and Azure ML
evidence/   Logs from the live PostgreSQL and Azure ML runs
figures/    Architecture, workflow and results charts
workflow/   Diagram sources (Graphviz .dot, draw.io)
review/     Earlier project phases: proposal, Part II report, ERDs
```

The full write-up is in `LotLink_PartIII_Team_Report.pdf`.

## Running it

```bash
# 1. ML pipeline and offline audit
python -m pip install -r requirements.txt
python code/train_evaluate.py --root .
python code/evaluate_service_history.py --root . --write-import
python code/audit_project.py                      # expect 26/26 checks passing

# 2. PostgreSQL (Docker, localhost:5433): load, verify, run queries and benchmark
export LOTLINK_DB_PASSWORD='choose-a-local-demo-password'
bash handoff/01_RUN_POSTGRES.sh

# 3. Azure ML batch job (needs an existing workspace and compute cluster)
AZ_RESOURCE_GROUP=YOUR_RG AZ_ML_WORKSPACE=YOUR_WS bash handoff/02_RUN_AZURE.sh

# Check the saved evidence from the live runs
python code/check_live_evidence.py --postgres evidence/postgres_20261203T050603Z --azure evidence/azure_20261203T064359Z
```

See [`QUICKSTART.md`](QUICKSTART.md) for the full steps and expected outputs.

## Data note

All operational records (customers, vehicles, sales, service orders) are synthetic. The NHTSA recall text is real public data. Benchmark timings come from a synthetic table and are not production measurements.

## Team

Built for CSCI-GA.2433 Database Systems at NYU by **James Lin**, **Emily Wang** and **Himanjal Sharma**. All three of us worked together on every component.

James led most of the development: the schema and physical design, the SQL, the ML pipeline, and the evaluation and evidence tooling. He also set up the Azure ML workspace and job with the teammate who held the Azure account.
