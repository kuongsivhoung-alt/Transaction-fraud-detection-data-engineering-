"""Step 2 - Load the historical data into historical_transactions.

Usage: python -m src.data_processing.load_data
"""
import pandas as pd
from sqlalchemy import text

from src.config import HISTORICAL_DATA, sql_engine
from src.data_processing.preprocessing import PAYSIM_NAMES

CHUNK = 10_000


def main():
    if not HISTORICAL_DATA.exists():
        raise SystemExit(f"{HISTORICAL_DATA} not found. Run: python -m src.data_processing.etl")
    engine = sql_engine()
    with engine.connect() as connection:
        existing = connection.execute(text("SELECT COUNT(*) FROM historical_transactions")).scalar()
    if existing:
        raise SystemExit(f"historical_transactions already has {existing:,} rows. Empty it before loading again.")
    loaded = 0
    for chunk in pd.read_csv(HISTORICAL_DATA, chunksize=CHUNK):
        chunk.rename(columns=PAYSIM_NAMES).to_sql("historical_transactions", engine,
                                                  if_exists="append", index=False)
        loaded += len(chunk)
        print(f"\rLoaded {loaded:,} transactions", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
