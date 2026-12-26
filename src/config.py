"""Paths and database settings shared by every pipeline step."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import URL, create_engine

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "paysim_dataset.csv"
HISTORICAL_DATA = ROOT / "data" / "processed" / "historical_data.csv"
LIVE_DATA = ROOT / "data" / "processed" / "stream_simulation_data.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_FILE = "best_fraud_detection_model.pkl"
SCALER_FILE = "preprocessing_scaler.pkl"

JDBC_PACKAGE = "com.mysql:mysql-connector-j:8.4.0"


def database_settings():
    """Read the connection settings from the environment or the local .env file."""
    load_dotenv(ROOT / ".env")
    names = ["DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        raise SystemExit(f"Missing database settings: {', '.join(missing)}. Copy .env.example to .env and fill it in.")
    settings = {n: os.environ[n] for n in names}
    settings["DB_PORT"] = os.getenv("DB_PORT") or "3306"
    return settings


def sql_engine():
    """SQLAlchemy engine for loading and streaming."""
    s = database_settings()
    return create_engine(URL.create("mysql+pymysql", username=s["DB_USER"], password=s["DB_PASSWORD"],
                                    host=s["DB_HOST"], port=int(s["DB_PORT"]), database=s["DB_NAME"]))


def jdbc_options():
    """Spark JDBC options for the same database."""
    s = database_settings()
    return {
        "url": f"jdbc:mysql://{s['DB_HOST']}:{s['DB_PORT']}/{s['DB_NAME']}",
        "user": s["DB_USER"],
        "password": s["DB_PASSWORD"],
        "driver": "com.mysql.cj.jdbc.Driver",
    }
