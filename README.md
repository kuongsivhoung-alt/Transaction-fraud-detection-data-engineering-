# Financial Fraud Detection

An academic project that detects fraudulent transactions in the PaySim dataset. A Random Forest model scores each transaction, and a Streamlit dashboard shows the results.

The original notebooks have been turned into runnable modules in `src/`; password-free copies are in `notebooks/`, and the original project files, including the Tableau workbook, are in `Notebook/`. The dashboard needs no database; the full pipeline uses a local MySQL database and PySpark.

## Quick start

Developed with Python 3.11. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run demo.py
```

Open the URL shown in the terminal. The demo starts by itself, but it needs `data/processed/stream_simulation_data.csv`, which is not included in the repository. See [Demo data](#demo-data).

## Live demo

`demo.py` replays 554,209 PaySim transactions through the dashboard in 20 batches. A full run takes about one minute.

- **Live simulation** pauses or resumes the replay.
- **Restart simulation** starts again from the first batch.
- **Fraud alert threshold** changes how high a score must be to count as fraud.

The transactions come from the 20% of PaySim that was set aside for live simulation and never used for training:

| Data | Transactions | Fraud | Use |
|---|---|---|---|
| Full PaySim dataset | 6,362,620 | 8,213 | Source |
| Historical data (80%) | 5,090,065 | 6,599 | Model training and testing |
| Live data (20%) | 1,272,555 | 1,614 | Live simulation |
| Live data, `TRANSFER` and `CASH_OUT` only | 554,209 | 1,614 | **Shown in the demo** |

The other types are left out because the model was not trained on them and they contain no fraud in PaySim. The order and arrival times are simulated, because PaySim records time only by the hour.

At the default threshold, the saved model flags 1,716 transactions and catches 1,611 of the 1,614 frauds (recall 99.81%, precision 93.88%).

To change the speed, edit `REFRESHES` and `PAUSE` at the top of `demo.py`.

### Demo data

Data files are not included in the repository. To create them:

1. Download the PaySim CSV and save it as `data/raw/paysim_dataset.csv` (494 MB).
2. Run `python -m src.data_processing.etl`. This needs Java 17 or later.

The ETL always uses 12 partitions and seed 42, so it reproduces the split the saved model was trained on.

## Full pipeline

```text
PaySim CSV
  -> 1. etl        -> historical_data.csv (80%)         -> 2. load_data -> historical_transactions
                                                        -> 3. train     -> artifacts/
                   -> stream_simulation_data.csv (20%)  -> 4. simulate  -> live_transactions
                                                                             -> 5. predict -> fraud_predictions
```

| Step | Command | Original notebook |
|---|---|---|
| 1. Split the raw data | `python -m src.data_processing.etl` | None; rebuilt from its output files |
| 2. Load historical data into MySQL | `python -m src.data_processing.load_data` | `load_data.ipynb` |
| 3. Train and save the best model | `python -m src.modeling.train` | `model_experiments.ipynb` |
| 4. Send live transactions to MySQL | `python -m src.streaming.simulate` | `stream_simulator.ipynb` |
| 5. Score new transactions with PySpark | `python -m src.inference.predict` | `pyspark_prediction.ipynb` |

Step 3 replaces the saved model. Add `--output-dir some_folder` to keep it.

Steps 2, 4, and 5 need a local MySQL server (tested with MySQL 9):

1. Copy `.env.example` to `.env` and fill in the MySQL password.
2. Create the database and tables: `mysql -h 127.0.0.1 -u root -p < sql/fraud_database.sql`
3. Run steps 4 and 5 in two terminals at the same time. Stop each with Ctrl+C.

Step 5 downloads the MySQL JDBC driver the first time it runs. Spark can take about half a minute to start.

### Changes from the notebooks

- **The database is a local MySQL server.** The notebooks used SQL Server on AWS RDS and still do.
- **Inference no longer stops at 500 transactions.** The notebook read up to 500 rows with no ordering or filter, so later rows could be missed. Each transaction now has an `id`, and scoring continues from the last one, even after a restart.
- **Only `TRANSFER` and `CASH_OUT` are scored.** The model was not trained on other types, so they are recorded as not fraud.
- **Each live transaction is sent once per run,** with its PaySim `step` restored. The notebook could send the same one repeatedly and always wrote step 1.
- **ROC-AUC uses probabilities** instead of 0/1 predictions.
- **The SQL script runs and can be run again.** The original had a missing parenthesis and used a table before creating it.
- **Passwords come from `.env`,** not from the code.

## Dashboard

The layout is based on the project's original Tableau dashboard:

- **Total Transaction:** number of transactions.
- **Total Amount Saved:** total amount of flagged transactions.
- **Total Detected Fraud:** transactions at or above the threshold.
- **Real-Time Risk Trend Line:** transactions and detected fraud by second of the minute (0-59). Different minutes are combined, so this is not a continuous timeline.
- **TOP 5 High Risk Account:** the five destination accounts with the largest total amount among those with at least one flagged transaction.
- **Risk Distribution:** share of flagged transactions by type.

Below the charts you can view the alerts, all scored transactions, and the score distribution, and download the results as a CSV. The last section compares the predictions with the PaySim fraud labels: accuracy, precision, recall, F1, and a confusion matrix.

## Model

`src/modeling/train.py` follows the original experiment in `notebooks/modeling/model_experiments.ipynb`:

1. Keep only `TRANSFER` and `CASH_OUT`, the only types that contain fraud in PaySim.
2. Split the data 80/20, stratified by the fraud label.
3. Add balance-difference features and one-hot encode the transaction type.
4. Fit StandardScaler and apply SMOTE on the training data only.
5. Compare three models and save the one with the highest recall.

Fraud-class results on the test set. Retraining with `train.py` gives the same figures as the notebook:

| Model | Recall | Precision | F1 |
|---|---|---|---|
| **Random Forest (saved)** | 99.70% | 94.47% | 97.01% |
| XGBoost | 99.47% | 82.01% | 89.90% |
| Logistic Regression | 94.09% | 4.58% | 8.74% |

The model was chosen using this same test set, so those figures may be slightly optimistic. On the separate live data used by the demo, recall is 99.81% and precision is 93.88%.

## Project structure

| Path | Contents |
|---|---|
| `demo.py` | Streamlit dashboard with a live replay of PaySim transactions |
| `artifacts/` | Saved model, scaler, and training metrics |
| `data/raw/`, `data/processed/` | Local data, not included |
| `notebooks/` | Notebook copies used by the tests |
| `Notebook/` | Original notebooks, SQL script, Tableau workbook, and model |
| `sql/` | MySQL schema script |
| `src/config.py` | Paths and database settings |
| `src/data_processing/` | ETL, database loading, and shared feature preparation |
| `src/modeling/` | Model training |
| `src/streaming/` | Live transaction simulator |
| `src/inference/` | PySpark scoring |
| `tests/` | Offline tests |

## Tests

```bash
python -m pytest tests
```

The tests need no database or PaySim data. They check that training, inference, and the dashboard build the same features as the notebooks, that `demo.py` runs on a small sample, and that training, streaming, and scoring behave correctly on small inputs. They do not cover model accuracy, the ETL, or the database connection.

## Known limitations

- The model was trained only on `TRANSFER` and `CASH_OUT`, so the dashboard shows only those types.
- Predictions are risk flags, not confirmed fraud.
- The live and training data share no transactions, but both are random samples of the same dataset. Of the 1,614 frauds in the demo, 1,036 have a fraud with the same amount and hour in the training data. Recall on the other 578 is 99.48%.
- PaySim is synthetic and its fraud is easy to spot: 97.7% of the frauds in the demo empty the sender's account exactly, and no normal transaction does. Expect lower performance on real bank data.
- The dashboard does not connect to the database. The live demo is a replay, not a real-time feed.
- Each demo refresh rescores every transaction so far, so the last batches are slower.
- The saved model requires scikit-learn 1.7.2, which `requirements.txt` pins.

## Security

The original notebooks contained a database password. It has been removed from the current files, but it should be treated as compromised and changed. Never commit `.env`, credentials, or transaction data, and check the PaySim license before sharing the dataset.
