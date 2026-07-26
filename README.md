# Mini Production ML System: Telecom Customer Churn

## Problem

This project predicts whether a telecom customer is likely to churn. The intended user is a customer-retention team that needs a churn class and probability to prioritise outreach.

This is a binary classification problem:

- `0`: No Churn
- `1`: Churn

## Dataset

The project uses the public [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

It contains 7,043 customer records describing services, contracts, tenure, payment methods, charges and churn outcomes.

## Repository Contents

- `Mini_Production_ML_System_Telco_Churn_Updated.ipynb`: repeatable training and evaluation pipeline
- `src/features.py`: shared offline and online feature logic
- `src/ingest.py`: idempotent batch-ingestion script
- `app/main.py`: FastAPI prediction service
- `monitoring/checks.py`: data-quality and drift checks
- `tests/test_system.py`: automated feature and API tests
- `config/monitoring_config.json`: alert and retraining thresholds
- `models/`: saved model
- `artifacts/`: evaluation, benchmark, monitoring and architecture outputs

## Reproduce the Project

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Open `Mini_Production_ML_System_Telco_Churn_Updated.ipynb` in Google Colab and run all cells from top to bottom.

   The notebook downloads the source data, prepares a 7,000-row historical file and a 43-row incoming batch, runs ingestion, trains and evaluates the models, saves the selected model, tests the API and creates monitoring artifacts.

3. The included processed data is the post-ingestion version. Re-running the ingestion script is safe because duplicate customer IDs are removed:

   ```bash
   python src/ingest.py
   ```

## Run the API

From the repository directory:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Available endpoints:

- `GET /health`
- `POST /predict`

## Run the Tests

```bash
pytest -q
```

The four tests cover shared feature creation, API health, prediction output and invalid-input rejection.

## Final Model Results

| Metric | Test result |
|---|---:|
| Accuracy | 0.7587 |
| Precision | 0.5333 |
| Recall | 0.7273 |
| F1-score | 0.6154 |
| ROC-AUC | 0.8318 |

Random Forest was promoted because it improved churn recall and F1-score while keeping the ROC-AUC reduction within the stated guardrail.

## Latest Clean-Run API Benchmark

The in-process Google Colab benchmark sent 100 requests through FastAPI TestClient after five warm-up requests.

| Metric | Result |
|---|---:|
| Average latency | 166.46 ms |
| P95 latency | 253.37 ms |
| Throughput | 6.01 requests/second |
| Failed requests | 0 |
| Error rate | 0.0% |

The provisional P95 target was 200 ms, so the latency target was not met in this run. In a real deployment this would create a performance alert and lead to profiling or serving optimisation; it would not trigger automatic model replacement.

## Monitoring

The monitoring plan covers:

- System metrics: latency, throughput and API error rate
- Data metrics: missing values, invalid values, duplicates and contract drift
- Model and business metrics: ROC-AUC, churn recall and retention outcomes when labels become available

A trigger starts an investigation or retraining review. It does not automatically replace the current model.

## Limitations

- API performance was measured locally using FastAPI TestClient in Google Colab.
- The test set was used as a simulated recent production batch because live production data was unavailable.
- The historical dataset may not represent every telecom market.
- Gender and senior-citizen status require subgroup performance and fairness review before real use.
- A live service would require authentication, secure hosting, customer-data controls and continuous monitoring.
