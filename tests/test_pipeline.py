"""Offline tests: no database or PaySim dataset required."""
import json
import re
import shutil
import textwrap
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import config
from src.data_processing.preprocessing import prepare_features
from src.inference.predict import OUTPUT, score
from src.modeling.train import train
from src.streaming.simulate import prepare_stream

ROOT = Path(__file__).resolve().parents[1]
RAW = pd.DataFrame(
    [
        [1, "TRANSFER", 181.0, "C1", 181.0, 0.0, "C2", 0.0, 0.0, 1, 0],
        [1, "CASH_OUT", 500000.0, "C3", 500000.0, 0.0, "C4", 1000.0, 501000.0, 1, 0],
        [2, "CASH_OUT", 100.0, "C5", 5000.0, 4900.0, "C6", 2000.0, 2100.0, 0, 0],
        [3, "TRANSFER", 2500.0, "C7", 0.0, 0.0, "C8", 90000.0, 92500.0, 0, 0],
    ],
    columns=["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
             "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"],
)


@pytest.fixture(scope="module")
def artifacts():
    return (joblib.load(ROOT / "artifacts/best_fraud_detection_model.pkl"),
            joblib.load(ROOT / "artifacts/preprocessing_scaler.pkl"))


def cell(notebook, marker):
    path = ROOT / "notebooks" / notebook
    if not path.exists():
        pytest.skip("original notebooks are on the notebooks branch")
    nb = json.loads(path.read_text(encoding="utf-8"))
    return next(s for s in ("".join(c["source"]) for c in nb["cells"]) if marker in s)


@pytest.fixture
def run_demo(tmp_path):
    """Run a copy of demo.py that reads a small CSV instead of the full PaySim file."""
    shutil.copy(ROOT / "demo.py", tmp_path)
    (tmp_path / "artifacts").symlink_to(ROOT / "artifacts")

    def run(data=None, **state):
        if data is not None:
            (tmp_path / "data/processed").mkdir(parents=True)
            data.rename(columns=str.lower).to_csv(tmp_path / "data/processed/stream_simulation_data.csv", index=False)
        st.cache_data.clear()
        app = AppTest.from_file(str(tmp_path / "demo.py"), default_timeout=60)
        for key, value in state.items():
            app.session_state[key] = value
        return app.run()
    return run


def test_features_match_scaler_columns(artifacts):
    assert list(prepare_features(RAW).columns) == list(artifacts[1].feature_names_in_)


def test_dashboard_features_match_training_notebook(artifacts):
    lower = RAW.rename(columns=str.lower).drop(columns="isfraud")
    ns = {"pd": pd, "np": np, "x_train": lower, "x_test": lower}
    for marker in ("def add_custom_features", "X_train_encoded = pd.get_dummies"):
        exec(cell("modeling/model_experiments.ipynb", marker), ns)
    trained = ns["X_test_encoded"].drop(columns="step", errors="ignore")
    pd.testing.assert_frame_equal(prepare_features(RAW), trained, check_dtype=False)


def test_dashboard_features_match_streaming_notebook(artifacts):
    source = cell("inference/pyspark_prediction.ipynb", "# 6.1")
    lines = source.split("\n")
    start = next(i for i, l in enumerate(lines) if "# 6.1" in l)
    end = next(i for i, l in enumerate(lines) if "# 6.5" in l)
    model, scaler = artifacts
    ns = {"pd": pd, "pdf_new": RAW.copy(), "scaler": scaler, "best_model": model}
    exec(textwrap.dedent("\n".join(lines[start:end])), ns)
    pd.testing.assert_frame_equal(prepare_features(RAW), ns["X_live"], check_dtype=False)
    np.testing.assert_allclose(ns["probs"], model.predict_proba(scaler.transform(prepare_features(RAW)))[:, 1])


def test_probabilities_are_valid(artifacts):
    model, scaler = artifacts
    p = model.predict_proba(scaler.transform(prepare_features(RAW)))
    assert p.shape == (len(RAW), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1)


def test_demo_scores_transactions(run_demo):
    payment = RAW.head(1).assign(type="PAYMENT")
    app = run_demo(pd.concat([RAW, payment]), live=False, shown=4)
    assert not app.exception and not app.error
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Total Transaction"] == "4"  # the PAYMENT row is left out
    flagged = app.main.dataframe[0].value
    assert metrics["Total Detected Fraud"] == str(len(flagged)) and (flagged["prediction"] == 1).all()
    assert metrics["Total Amount Saved"] == f"{flagged['amount'].sum():,.2f}"
    assert {"Accuracy", "Precision", "Recall", "F1-score"} <= metrics.keys()


def test_demo_replays_until_all_transactions_arrive(run_demo):
    app = run_demo(RAW.head(2))
    assert not app.exception and app.metric[0].value == "2"


def test_demo_restart_returns_to_first_batch(run_demo):
    app = run_demo(RAW, live=False, shown=4)
    app.sidebar.toggle[0].set_value(False)
    app.sidebar.button[0].click().run()
    assert not app.exception and app.metric[0].value == "4"  # restart resumes the replay, which then finishes


def test_demo_without_alerts(run_demo):
    app = run_demo(RAW.iloc[[2]], live=False)
    assert not app.exception and not app.error and len(app.main.info) == 2


def test_demo_reports_missing_data(run_demo):
    app = run_demo()
    assert not app.exception and len(app.error) == 1


def test_inference_scores_only_trained_types(artifacts):
    live = pd.concat([RAW, RAW.head(1).assign(type="PAYMENT")], ignore_index=True)
    live.insert(0, "id", range(11, 16))
    live["amount"] = live["amount"].map(lambda v: Decimal(str(v)))  # as returned by MySQL
    out = score(live, *artifacts)
    model, scaler = artifacts
    assert list(out.columns) == OUTPUT and list(out["transaction_id"]) == list(range(11, 16))
    np.testing.assert_array_equal(out["prediction"][:4], model.predict(scaler.transform(prepare_features(RAW))))
    assert out["prediction"].iloc[4] == 0


def test_stream_restores_step():
    hours = ["2026-01-01T00:00:00.000+07:00", "2026-01-02T01:00:00.000+07:00"]
    stream = prepare_stream(pd.DataFrame({"transaction_timestamp": hours}), seed=1).sort_values("step")
    assert list(stream["step"]) == [1, 26] and list(stream["transaction_timestamp"]) == hours


def test_training_selects_highest_recall():
    data = pd.concat([RAW] * 50, ignore_index=True)
    data["amount"] += np.arange(len(data)) / 100
    best, models, scaler, metrics = train(data)
    assert set(models) == set(metrics) and metrics[best]["recall"] == max(m["recall"] for m in metrics.values())
    assert list(scaler.feature_names_in_) == list(prepare_features(RAW).columns)


def test_missing_database_settings_are_reported(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda path: None)
    for name in ["DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD"]:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="DB_PASSWORD"):
        config.database_settings()


def test_no_chinese_text():
    cjk = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")
    files = [p for p in ROOT.rglob("*")
             if p.suffix in {".py", ".ipynb", ".md", ".sql", ".txt", ".twb"}
             and not {".venv", "venv"} & set(p.parts)]
    # json.loads also decodes \\uXXXX escapes, which a plain text search would miss.
    bad = [str(p) for p in files if cjk.search(
        json.dumps(json.loads(p.read_text(encoding="utf-8")), ensure_ascii=False)
        if p.suffix == ".ipynb" else p.read_text(encoding="utf-8"))]
    assert not bad
