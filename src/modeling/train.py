"""Step 3 - Train three models on the historical data and save the one with the highest fraud recall.

Usage: python -m src.modeling.train [--output-dir DIR]
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ARTIFACTS, HISTORICAL_DATA, MODEL_FILE, SCALER_FILE
from src.data_processing.preprocessing import prepare_features, read_transactions, select_high_risk

SEED = 42


def build_models():
    return {
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random_Forest": RandomForestClassifier(max_depth=14, n_estimators=100, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=-1),
    }


def evaluate(model, x, y):
    predicted = model.predict(x)
    return {
        "recall": recall_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, model.predict_proba(x)[:, 1]),  # needs probabilities, not 0/1 predictions
        "confusion_matrix": confusion_matrix(y, predicted).tolist(),
    }


def train(data):
    """Return (best model name, fitted models, scaler, metrics on the test split)."""
    data = select_high_risk(data)
    x_train, x_test, y_train, y_test = train_test_split(
        data.drop(columns="isFraud"), data["isFraud"], test_size=0.2, stratify=data["isFraud"], random_state=SEED)
    # The scaler and SMOTE see the training split only, so nothing leaks from the test split.
    scaler = StandardScaler()
    x_train = scaler.fit_transform(prepare_features(x_train))
    x_test = scaler.transform(prepare_features(x_test))
    x_train, y_train = SMOTE(random_state=SEED).fit_resample(x_train, y_train)

    models, metrics = build_models(), {}
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        model.fit(x_train, y_train)
        metrics[name] = evaluate(model, x_test, y_test)
    best = max(metrics, key=lambda name: metrics[name]["recall"])
    return best, models, scaler, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS, help="replaces the model files in this folder")
    args = parser.parse_args()
    if not HISTORICAL_DATA.exists():
        raise SystemExit(f"{HISTORICAL_DATA} not found. Run: python -m src.data_processing.etl")

    best, models, scaler, metrics = train(read_transactions(HISTORICAL_DATA))
    print(pd.DataFrame(metrics).T.drop(columns="confusion_matrix").astype(float).round(4))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best], args.output_dir / MODEL_FILE)
    joblib.dump(scaler, args.output_dir / SCALER_FILE)
    (args.output_dir / "metrics.json").write_text(json.dumps({"best_model": best, "test_metrics": metrics}, indent=2))
    print(f"Saved {best} to {args.output_dir}")


if __name__ == "__main__":
    main()
