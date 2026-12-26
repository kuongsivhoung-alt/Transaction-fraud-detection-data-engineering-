"""Step 1 - ETL: split raw PaySim into historical data (80%) and unseen live data (20%).

Usage: python -m src.data_processing.etl
"""
import shutil
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.config import HISTORICAL_DATA, LIVE_DATA, RAW_DATA

# randomSplit depends on both the seed and the partition count. local[12] gives 12 partitions on any machine,
# which reproduces the split the saved model was trained on.
MASTER = "local[12]"
SEED = 42


def transform(raw):
    """Lowercase the column names and replace the hourly step with a timestamp (step 1 = 2026-01-01 00:00)."""
    columns = [F.col(c).alias(c.lower()) for c in raw.columns if c != "step"]
    timestamp = F.expr("timestamp'2026-01-01 00:00:00' + make_interval(0, 0, 0, 0, step - 1, 0, 0)")
    return raw.select(*columns, timestamp.alias("transaction_timestamp"))


def write_csv(df, path):
    """Write one CSV file instead of a Spark output folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp)
        shutil.move(next(Path(tmp).glob("part-*.csv")), path)


def main():
    if not RAW_DATA.exists():
        raise SystemExit(f"Raw data not found: {RAW_DATA}. Download the PaySim CSV and save it there.")
    spark = (SparkSession.builder.appName("PaySimETL").master(MASTER)
             .config("spark.driver.memory", "4g")
             .config("spark.sql.session.timeZone", "Asia/Bangkok")
             .getOrCreate())
    try:
        raw = spark.read.csv(str(RAW_DATA), header=True, inferSchema=True)
        historical, live = transform(raw).randomSplit([0.8, 0.2], seed=SEED)
        for df, path in ((historical, HISTORICAL_DATA), (live, LIVE_DATA)):
            write_csv(df, path)
            print(f"{path.name}: {df.count():,} transactions")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
