"""Train the freight-rate models.

Trains TWO gradient-boosted models on data/train_test.csv:

  1. `model_full.joblib`   - uses every feature, including market_index and
     quote_signal. Used to score data/validation.csv, which carries those
     two columns.
  2. `model_no_signal.joblib` - excludes market_index / quote_signal (they
     are not available for the December forecast rows) and instead relies
     on seasonality (month, day-of-week, day-of-year, week-of-year) plus
     lane/equipment/weight to capture the rate trend. Used to score
     data/december_chart_inputs.csv.

Both models are evaluated with a TIME-BASED split (last 15% of dates held
out) rather than a random split, since this is time-series-like data and a
random split would leak nearby-day market conditions between train and
test. Metrics (MAE, RMSE, MAPE, R^2) are printed and saved to
training_report.json.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score

from features import clean_frame, engineer_features

RANDOM_STATE = 42


def time_split(df: pd.DataFrame, holdout_frac: float = 0.15):
    cutoff = df["date"].quantile(1 - holdout_frac, interpolation="nearest")
    train = df[df["date"] < cutoff].copy()
    test = df[df["date"] >= cutoff].copy()
    return train, test


def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"[{label}] MAE=${mae:,.2f}  RMSE=${rmse:,.2f}  MAPE={mape:.2f}%  R2={r2:.4f}")
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def fit_one(raw: pd.DataFrame, use_signals: bool, label: str):
    df = clean_frame(raw)

    train_raw, test_raw = time_split(df)

    medians = {
        "weight": train_raw["weight"].median(),
        "market_index": train_raw["market_index"].median(),
    }

    X_train = engineer_features(train_raw, medians, use_signals)
    y_train = train_raw["posted_rate"].values
    X_test = engineer_features(test_raw, medians, use_signals)
    y_test = test_raw["posted_rate"].values

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=400,
        max_leaf_nodes=31,
        learning_rate=0.05,
        l2_regularization=0.1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    train_metrics = evaluate(y_train, model.predict(X_train), f"{label} / train")
    test_metrics = evaluate(y_test, model.predict(X_test), f"{label} / time-holdout")

    # Refit on ALL development data (train+holdout) before it is used for
    # final scoring, now that we know performance from the held-out split.
    medians_full = {
        "weight": df["weight"].median(),
        "market_index": df["market_index"].median(),
    }
    X_full = engineer_features(df, medians_full, use_signals)
    y_full = df["posted_rate"].values
    final_model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=400,
        max_leaf_nodes=31,
        learning_rate=0.05,
        l2_regularization=0.1,
        random_state=RANDOM_STATE,
    )
    final_model.fit(X_full, y_full)

    return final_model, medians_full, {"train": train_metrics, "holdout": test_metrics}


def main():
    raw = pd.read_csv("data/train_test.csv")

    full_model, full_medians, full_metrics = fit_one(raw, use_signals=True, label="full-signal model")
    ns_model, ns_medians, ns_metrics = fit_one(raw, use_signals=False, label="no-signal (seasonal) model")

    joblib.dump({"model": full_model, "medians": full_medians}, "model_full.joblib")
    joblib.dump({"model": ns_model, "medians": ns_medians}, "model_no_signal.joblib")

    report = {"full_signal_model": full_metrics, "no_signal_model": ns_metrics}
    with open("training_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved model_full.joblib, model_no_signal.joblib, training_report.json")


if __name__ == "__main__":
    main()
