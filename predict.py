"""Score data/validation.csv and data/december_chart_inputs.csv with the
trained models and write the two submission files."""
from __future__ import annotations

import joblib
import pandas as pd

from features import engineer_features

FULL = joblib.load("model_full.joblib")
NO_SIGNAL = joblib.load("model_no_signal.joblib")


def predict_validation():
    val = pd.read_csv("data/validation.csv")
    template = pd.read_csv("data/validation_predictions_template.csv")

    X = engineer_features(val, FULL["medians"], use_signals=True)
    val = val.copy()
    val["predicted_rate"] = FULL["model"].predict(X)

    out = template[["load_id"]].merge(val[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert out["predicted_rate"].isna().sum() == 0, "missing predictions for some load_id"
    out.to_csv("validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(out):,} rows)")


def predict_december():
    dec = pd.read_csv("data/december_chart_inputs.csv")
    X = engineer_features(dec, NO_SIGNAL["medians"], use_signals=False)
    dec = dec.copy()
    dec["predicted_rate"] = NO_SIGNAL["model"].predict(X)
    dec.to_csv("data/december_chart_inputs.csv", index=False)
    print("Filled predicted_rate in data/december_chart_inputs.csv")


if __name__ == "__main__":
    predict_validation()
    predict_december()
