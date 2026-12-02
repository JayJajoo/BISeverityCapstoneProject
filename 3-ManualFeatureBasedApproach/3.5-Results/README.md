# 3.5 Results: best XGBoost trial per model and Gini at every checkpoint

| File | Content |
|---|---|
| `3.5.1-XGBoost-Results.ipynb` | Reads every finished trial's JSON from S3 (written by `3.4-ModelTraining`), keeps the trial with the highest validation Gini per model, loads its model and scores train, validation and test at every snapshot day. Prints the per-checkpoint table and saves it. |
| `xgb_gini_by_day.csv` | The saved results: one row per model, snapshot day and split with the rows, events (attorney, litigation) or mean band (severity) and the Gini. Counts and Gini only, no claim data. Read by `4-ModelComparison`. |

## Best trials

| Model | Best trial (by validation Gini) | Metric |
|---|---|---|
| Attorney | 36 | Gini |
| Litigation | 43 | Gini |
| Severity | 16 | support-weighted ordinal Gini |

## Test Gini at every checkpoint

| Day | Attorney | Litigation | Severity |
|---|---|---|---|
| 1 | 0.192 | 0.271 | 0.267 |
| 7 | 0.204 | – | – |
| 15 | 0.215 | – | – |
| 30 | 0.267 | – | – |
| 60 | 0.361 | – | – |
| 90 | 0.373 | 0.304 | 0.450 |
| 180 | 0.516 | 0.358 | 0.510 |
| 270 | – | 0.435 | 0.470 |
| 365 | 0.482 | 0.442 | 0.560 |
| 540 | – | 0.413 | 0.560 |
| 730 | 0.499 | 0.476 | 0.560 |
| 810 | – | 0.455 | 0.550 |
| 900 | – | 0.423 | 0.560 |
| 1,095 | 0.667* | 0.402* | 0.600 |
| 1,460 | – | 0.110* | 0.550 |
| 1,825 | – | – | 0.550 |

\* fewer than 100 test events, not reliable. Train and validation Gini per checkpoint are in the notebook and the CSV.
