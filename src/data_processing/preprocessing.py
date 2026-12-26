"""Feature preparation shared by training, inference, and the dashboard."""
import numpy as np
import pandas as pd

# Fraud occurs only in these types in PaySim, so the model is trained on them alone.
HIGH_RISK_TYPES = ["TRANSFER", "CASH_OUT"]

# The ETL writes lowercase names; the database and feature code use the PaySim spelling.
PAYSIM_NAMES = {
    "nameorig": "nameOrig", "oldbalanceorg": "oldbalanceOrg", "newbalanceorig": "newbalanceOrig",
    "namedest": "nameDest", "oldbalancedest": "oldbalanceDest", "newbalancedest": "newbalanceDest",
    "isfraud": "isFraud", "isflaggedfraud": "isFlaggedFraud",
}


def read_transactions(path):
    """Read an ETL output file and restore the PaySim column names."""
    return pd.read_csv(path).rename(columns=PAYSIM_NAMES)


def select_high_risk(df):
    return df[df["type"].isin(HIGH_RISK_TYPES)]


def prepare_features(df):
    """Build the 10 model features, in the order and spelling the scaler was fitted on."""
    required = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    x = df.copy()
    x["errorBalanceorig"] = x["newbalanceOrig"] + x["amount"] - x["oldbalanceOrg"]
    x["errorBalancedest"] = x["newbalanceDest"] - x["oldbalanceDest"]
    x = x.drop(columns=[c for c in ["nameOrig", "nameDest", "step", "isFraud"] if c in x.columns])
    x = pd.get_dummies(x, columns=["type"], dtype=int)
    # Training was restricted to TRANSFER and CASH_OUT; ensure the model sees the same dummy columns.
    for c in ["type_CASH_OUT", "type_TRANSFER"]:
        if c not in x.columns:
            x[c] = 0
    x = x.select_dtypes(include=[np.number])
    # Model artifact was trained on 10 scaled features. Keep a stable expected layout.
    expected = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                "isFlaggedFraud", "errorBalanceorig", "errorBalancedest", "type_CASH_OUT", "type_TRANSFER"]
    for c in expected:
        if c not in x.columns:
            x[c] = 0
    x = x[expected].replace([np.inf, -np.inf], np.nan).fillna(0)
    # The scaler was fitted on lowercase raw column names; scikit-learn rejects any other spelling.
    return x.rename(columns={c: c.lower() for c in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                                                    "newbalanceDest", "isFlaggedFraud"]})
