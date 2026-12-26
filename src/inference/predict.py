"""Step 5 - Score new rows of live_transactions with PySpark and write them to fraud_predictions.

Usage: python -m src.inference.predict [--once]
"""
import argparse
import time
import traceback
from datetime import datetime

import joblib
import numpy as np
from pyspark.sql import SparkSession

from src.config import ARTIFACTS, JDBC_PACKAGE, MODEL_FILE, SCALER_FILE, jdbc_options
from src.data_processing.preprocessing import HIGH_RISK_TYPES, prepare_features

BATCH_SIZE = 500
POLL_SECONDS = 3
AMOUNTS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
OUTPUT = ["transaction_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
          "nameDest", "oldbalanceDest", "newbalanceDest", "prediction", "timestamp"]


def score(transactions, model, scaler):
    """Return the rows for fraud_predictions. Types the model was not trained on are recorded as 0 (not fraud)."""
    out = transactions.rename(columns={"id": "transaction_id"})
    out[AMOUNTS] = out[AMOUNTS].astype(float)  # SQL DECIMAL arrives as Python Decimal
    prediction = np.zeros(len(out), dtype=int)
    high_risk = out["type"].isin(HIGH_RISK_TYPES).to_numpy()
    if high_risk.any():
        prediction[high_risk] = model.predict(scaler.transform(prepare_features(out[high_risk])))
    out["prediction"] = prediction.astype(float)
    out["timestamp"] = datetime.now()
    return out[OUTPUT]


def read_query(spark, query):
    return spark.read.format("jdbc").options(**jdbc_options()).option("query", query).load()


def process_batch(spark, model, scaler):
    """Score the oldest unscored transactions and return how many there were."""
    # The last scored id is kept in the database, so a restart neither skips nor repeats transactions.
    last_id = read_query(spark, "SELECT COALESCE(MAX(transaction_id), 0) AS last_id FROM fraud_predictions").first()[0]
    new = read_query(spark, f"SELECT * FROM live_transactions WHERE id > {last_id} ORDER BY id LIMIT {BATCH_SIZE}").toPandas()
    if new.empty:
        return 0
    predictions = score(new, model, scaler)
    # One partition means one database transaction, so a failed batch leaves nothing behind.
    (spark.createDataFrame(predictions).coalesce(1).write.format("jdbc").options(**jdbc_options())
     .option("dbtable", "fraud_predictions").mode("append").save())
    print(f"Scored {len(new)} transactions, {int(predictions['prediction'].sum())} flagged as fraud", flush=True)
    return len(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--once", action="store_true", help="score everything waiting, then stop")
    args = parser.parse_args()

    jdbc_options()  # fail early if the settings are missing
    model = joblib.load(ARTIFACTS / MODEL_FILE)
    scaler = joblib.load(ARTIFACTS / SCALER_FILE)
    spark = SparkSession.builder.appName("FraudDetection").config("spark.jars.packages", JDBC_PACKAGE).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    print("Waiting for new transactions...", flush=True)
    try:
        while True:
            try:
                count = process_batch(spark, model, scaler)
            except Exception:
                if args.once:
                    raise
                traceback.print_exc()  # keep polling after a temporary database error
                count = 0
            if count == 0:
                if args.once:
                    break
                time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nInference stopped.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
