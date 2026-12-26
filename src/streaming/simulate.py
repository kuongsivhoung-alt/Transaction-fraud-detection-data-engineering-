"""Step 4 - Simulate live banking: insert unseen transactions into live_transactions in small bursts.

Usage: python -m src.streaming.simulate [--bursts N] [--burst-size N] [--interval SECONDS]
"""
import argparse
import datetime
import random
import time

import pandas as pd

from src.config import LIVE_DATA, sql_engine
from src.data_processing.preprocessing import read_transactions

START = pd.Timestamp("2026-01-01", tz="Asia/Bangkok")


def prepare_stream(live, seed=None):
    """Shuffle the transactions and restore the PaySim step from the ETL timestamp."""
    live = live.sample(frac=1, random_state=seed).reset_index(drop=True)
    elapsed = pd.to_datetime(live["transaction_timestamp"]) - START
    live["step"] = (elapsed // pd.Timedelta(hours=1) + 1).astype(int)
    return live


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bursts", type=int, help="stop after this many bursts (default: until Ctrl+C)")
    parser.add_argument("--burst-size", type=int, default=4, help="largest burst; each has 1 to this many transactions")
    parser.add_argument("--interval", type=float, default=1.0, help="shortest wait between bursts, in seconds")
    args = parser.parse_args()
    if not LIVE_DATA.exists():
        raise SystemExit(f"{LIVE_DATA} not found. Run: python -m src.data_processing.etl")

    engine = sql_engine()
    stream = prepare_stream(read_transactions(LIVE_DATA))
    sent = bursts = 0
    try:
        # Each transaction is sent once.
        while sent < len(stream) and (args.bursts is None or bursts < args.bursts):
            burst = stream.iloc[sent:sent + random.randint(1, args.burst_size)].copy()
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            burst["transaction_timestamp"] = now
            burst.to_sql("live_transactions", engine, if_exists="append", index=False)
            sent += len(burst)
            bursts += 1
            print(f"[{now}] Sent {len(burst)} transactions. Total: {sent:,}", flush=True)
            time.sleep(random.uniform(args.interval, args.interval * 1.5))
    except KeyboardInterrupt:
        print("\nSimulation stopped.")


if __name__ == "__main__":
    main()
