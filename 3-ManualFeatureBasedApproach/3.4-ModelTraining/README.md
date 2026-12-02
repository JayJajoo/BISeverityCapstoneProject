# 3.4 Model training (XGBoost + Optuna on SageMaker)

Trains one XGBoost model per target on the final datasets of `3.3-Feature-Encoding.ipynb`. Hyperparameters are
tuned with Optuna in one SageMaker training job per model, the same way as the embedding models in
`2-EmbeddingBasedApproach/2.3-ModelTraining`.

| Study | Target | Objective | Class weights | Selected on (validation) |
|---|---|---|---|---|
| `attorney` | Attorney | `binary:logistic` | positives × neg/pos | Gini |
| `litigation` | Litigation | `binary:logistic` | positives × neg/pos | Gini |
| `severity_gini` | Severity | `multi:softprob`, 5 bands | band k × train rows / (5 × rows in band k) | support-weighted ordinal Gini |

The validation Gini is optimised directly: it is XGBoost's evaluation metric (`custom_metric`, maximised), so it
picks the best boosting round, the median pruner watches it after every round and Optuna maximises it.

## Files

| File | What it does |
|---|---|
| `3.4.1-launch_sagemaker.py` | Runs on your machine. Reads bucket, prefixes, region and role from `config.py` and launches `3.4.2-tune.py` as a SageMaker (SDK v3 `ModelTrainer`) job. Run it once per model. |
| `3.4.2-tune.py` | The job: loads the model's `train / val / test` parquet files from S3, bins them once (`QuantileDMatrix`), runs the Optuna search and saves every finished trial to S3. Logs each trial's hyperparameters, best round and train / val / test Gini, and every S3 save. |
| `requirements.txt` | Packages installed in the training container (`xgboost`, `optuna`, `pyarrow`, `pandas`, `scikit-learn`, `boto3`). |

## How to run

```
python 3.4.1-launch_sagemaker.py --model Attorney   --dry-run        # print the job config, launch nothing
python 3.4.1-launch_sagemaker.py --model Attorney
python 3.4.1-launch_sagemaker.py --model Litigation
python 3.4.1-launch_sagemaker.py --model Severity
```

The training job only receives this folder, so it can't import `config.py`. `3.4.1-launch_sagemaker.py` passes
`S3_BUCKET`, `LLM_MODEL_DATA_PREFIX`, `LLM_XGB_RUNS_PREFIX` and `AWS_REGION` to `3.4.2-tune.py` as hyperparameters.
Set `SAGEMAKER_ROLE_ARN` in `config.py` first. For a quick local check: `python 3.4.2-tune.py --model Attorney --smoke
--bucket ... --data-prefix ... --runs-base ...` (2 trials, at most 30 rounds, CPU).

## Pseudocode (`3.4.2-tune.py`)

```
load train / val / test for the model; class weights from train; bin once (256 bins)
for trial in 1..50 (TPE, seed 42):
    sample learning_rate, max_depth, min_child_weight, subsample, colsample_bytree, colsample_bynode,
           gamma, reg_lambda, reg_alpha
    boost up to 5,000 rounds; after every round score val Gini
        report it to Optuna -> prune if below the median of earlier trials (after 5 warm-up rounds)
        stop after 8 rounds without a better val Gini; keep the best round
    score train / val / test Gini at the best round
    save the model + trial JSON to S3; sync study.db to S3
summary of the study -> _SUMMARY.json
```

## Search space

| Parameter | Range |
|---|---|
| `learning_rate` | 0.01 – 0.3 (log) |
| `max_depth` | 3 – 10 |
| `min_child_weight` | 1 – 100 (log) |
| `subsample` | 0.5 – 1 |
| `colsample_bytree` | 0.3 – 1 |
| `colsample_bynode` | 0.3 – 1 |
| `gamma` | 0 – 5 |
| `reg_lambda` | 1e-3 – 10 (log) |
| `reg_alpha` | 1e-3 – 10 (log) |

Fixed: `hist` trees, 256 bins, at most 5,000 rounds, patience 8, seed 42. Test is logged, never used for selection.

## S3 output (under `LLM_XGB_RUNS_PREFIX/<study>/`)

`models/trial_N.ubj`, `trials/trial_N.json` (parameters, best round, train / val / test Gini, class weights),
`study.db` (a stopped job resumes and only runs the trials still missing) and `_SUMMARY.json`. Pruned trials save
nothing. `3.5-Results` picks the best trial from the trial JSONs.
