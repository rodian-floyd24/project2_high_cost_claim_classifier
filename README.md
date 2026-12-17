# Medicare claims | Predicting high-cost cases a year ahead

**If an analyst could review only 10% of records, how many of next year’s high-cost cases would they find?** On the held-out sample of 33,857 synthetic Medicare beneficiary-years, the top 10% ranked by gradient boosting contained **1,521 of 3,536 high-cost cases**. That’s **43.0%** of cases, about **4.3 times** the share expected from random selection.

[See the app](report_artifacts/submission_evidence/live_app_home_2026-05-12.png) · [Compare models](report_artifacts/final_results_table.md) · [Read the model card](docs/final_model_card.md) · [Technical report](report_artifacts/full_project_implementation_report.pdf)

## What I built

A **PySpark** pipeline on **Databricks** turns CMS synthetic claims into annual records for each beneficiary. A **FastAPI** service scores a profile, and a **Streamlit** app displays risk, contributing factors and alternative outreach scenarios.

![The risk model scores a profile, then a simulated policy compares outreach options](report_artifacts/architecture_diagram.svg)

The model uses one year of claims, enrollment and health history to predict whether the following year’s cost will reach **$10,420**. That cutoff is the 90th percentile of next-year costs in the training data. All years for a given beneficiary stay in the same split.

## What the comparison revealed

| Model | ROC AUC | Precision–recall AUC | Cases found in the top 10% |
|---|---:|---:|---:|
| Gradient boosting | **0.8333** | **0.4653** | 43.01% |
| Logistic regression | 0.8311 | 0.4600 | **43.13%** |
| Random forest | 0.8324 | 0.4585 | 42.76% |
| XGBoost | 0.8295 | 0.4476 | 42.31% |

**The choice depends on review capacity.** The app uses gradient boosting because it led on both ranking metrics. At a fixed 10% review budget, logistic regression found four more cases. That small difference makes the simpler model a useful benchmark. [Download the held-out results](report_artifacts/final_results_table_test.csv)

**Intended use.** This is a demonstration using CMS DE-SynPUF synthetic data. The outreach simulation uses assumed rewards and transitions. Its recommendations do not establish treatment effects or cost savings. The prototype requires human review and has no approval for coverage, benefits, pricing, reserving, clinical care or adverse consumer decisions.

## Explore the implementation

| Component | What to look for |
|---|---|
| [Claims processing](databricks/03_gold.py) | Building one row per beneficiary and year from claims history. |
| [Model evaluation](databricks/modeling_utils.py) | Keeping beneficiary histories together and evaluating the ranking on unseen people. |
| [Shared feature definitions](shared/feature_contract.py) | Keeping feature names and order consistent from training through scoring. |
| [API](backend/app.py) and [interface](frontend/app.py) | Turning a score into an explanation and an interactive scenario comparison. |
| [Tests](tests) | Checking the target, data splits, model signature, scoring and monitoring rules. |

## Run the demo locally

From the repository root, use Python 3.11 and the serving dependencies for the saved scikit-learn 1.3.0 model. The demo loads a stored model and does not require a new Databricks training run.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-serving-py311.txt -r frontend/requirements.txt pytest
bash run_backend.sh
```

In a second terminal, from the same directory, check the API and start the interface.

```bash
source .venv/bin/activate
curl http://127.0.0.1:8000/health
bash run_frontend.sh
```

Open [Streamlit](http://localhost:8501) and try the demo profiles. Compare changes in the risk estimate with changes in the suggested outreach action. Set `PREDICTION_API_URL` to point the frontend at a different API.

<details>
<summary><strong>How the risk model and policy simulation fit together</strong></summary>

The supervised model estimates next-year high-cost risk. The policy simulator groups profiles into 108 states using risk tier, chronic burden, utilization and prior intervention status. Tabular Q-learning compares no action, low-touch outreach, a care coordination call and intensive case management. Its estimated values depend on the transition and reward assumptions.

The training workflow uses a beneficiary-level hash split, `xxhash64_bene_id_mod_100_v2_beneficiary_hash_holdout`. Buckets 0–14 form the test set, 15–29 form validation and 30–99 form training. The workflow tunes on development data and reserves test performance for the final comparison.

The shared feature version is `gold_features_v2_utilization_chronic_structure`. The [artifact checks](tests/test_artifact_consistency.py) compare the MLflow signature with `MODEL_FEATURE_ORDER`. The [scoring checks](tests/test_backend_scoring_equivalence.py) verify backend feature calculations and column order.

</details>

<details>
<summary><strong>API endpoints, tests and deployment notes</strong></summary>

| Endpoint | Response |
|---|---|
| `POST /decision_support` | Risk, state, recommendation and simulation |
| `POST /predict` | Supervised risk score |
| `POST /state` | Current simulation state |
| `POST /recommend_action` | Action, Q-values and rationale |
| `POST /simulate` | Side-by-side action scenarios |
| `GET /metadata` | Model and policy metadata |
| `GET /health` | Artifact loading status |

Run checks in the active environment. See the [development dependencies](requirements-dev.txt), [deployment guide](docs/deployment_runbook.md) and [serving changes](report_artifacts/technical_upgrade_walkthrough.md) for details.

```bash
python -m compileall backend tests test_project.py
python -m pytest
bash scripts/run_local_tests.sh
python test_project.py
python scripts/generate_validation_packet.py
```

The original distributed systems demonstration used `rayodian-ncf.com` and the AWS API Gateway endpoint below. The [archived health check](report_artifacts/submission_evidence/live_health_2026-05-12.json) records that deployment. Availability and model version can change. For a deployed instance you control, run the integration check against its base URL.

```bash
PROJECT2_API_URL="https://t8youvvy3f.execute-api.us-east-1.amazonaws.com" python3 test_project.py
```

</details>
