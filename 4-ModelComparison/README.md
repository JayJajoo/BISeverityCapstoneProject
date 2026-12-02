# 4. Model comparison

`4.1-Model-Comparison.ipynb` puts the two strategies side by side, three targets each, on the same checkpoints and
the same claim split.

| Input | From |
|---|---|
| Note embeddings (neural network) | the best-model predictions in `PREDICTIONS_DIR` (2.5); the per-checkpoint Gini is saved to `emb_gini_by_day.csv`, which the notebook reads when the prediction files are not available |
| LLM features (XGBoost) | `../3-ManualFeatureBasedApproach/3.5-Results/xgb_gini_by_day.csv` |

The notebook prints the test Gini of both strategies at every checkpoint with the gap between them, and saves:

| Figure | Content |
|---|---|
| `figures/gini_by_day_train_val_test_both.png` | train / val / test Gini at every checkpoint; top row embeddings, bottom row LLM features |
| `figures/test_gini_head_to_head.png` | test Gini of both strategies per target, with the test rows behind each point |

Checkpoints with fewer than 100 test events are shaded or drawn hollow: their Gini is not reliable.
