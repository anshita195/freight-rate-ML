# Freight Rate Prediction 

## Approach summary

Two `HistGradientBoostingRegressor` models are trained on `data/train_test.csv`:

- **`model_full`** — uses distance, weight, equipment, date-seasonality, `market_index`,
  and `quote_signal`. Used to score `data/validation.csv` (which includes both signal columns).
- **`model_no_signal`** — same features minus `market_index`/`quote_signal`, since those
  are not available in `data/december_chart_inputs.csv`. Seasonality (month, day-of-week,
  day-of-year, week-of-year) stands in for the missing signals.

Both are evaluated on a **chronological** train/validation split (last 15% of dates held out)
before being refit on the full development set for final scoring. See
`Freight_Rate_Modeling_Report.docx` for full EDA, data-quality notes, metrics, and the
December forecast chart.

## Files

```
data/
  train_test.csv                     
  validation.csv                     
  validation_predictions_template.csv
  december_chart_inputs.csv          # predicted_rate col filled by predict.py
features.py                          # cleaning + feature engineering
train_model.py                       # trains + evaluates model_full and model_no_signal
predict.py                           # scores validation.csv and december_chart_inputs.csv
score.py                             # provided scorer (validates outputs, builds the chart)
validation_predictions.csv           # final output: load_id, predicted_rate
Freight_Rate_Modeling_Report.docx    # written report
scorer_results/candidate_december.png
requirements.txt
```

## Run it

```bash
python -m pip install -r requirements.txt
python -m pip install joblib          # model persistence, not in requirements.txt

python train_model.py                 # trains model_full.joblib, model_no_signal.joblib
python predict.py                     # writes validation_predictions.csv,
                                       # fills data/december_chart_inputs.csv

python score.py --predictions validation_predictions.csv \
                 --december-predictions data/december_chart_inputs.csv
```

`score.py` validates both files and writes `scorer_results/candidate_december.png`.
