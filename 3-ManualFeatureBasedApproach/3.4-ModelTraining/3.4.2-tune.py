"""
Optuna tuning of one XGBoost model on the 3.3 datasets, run as a SageMaker training job (one job per model):
  --model Attorney    (binary:logistic, selected on Gini)                          -> study "attorney"
  --model Litigation  (binary:logistic, selected on Gini)                          -> study "litigation"
  --model Severity    (multi:softprob, selected on support-weighted ordinal Gini)  -> study "severity_gini"

The validation Gini is XGBoost's evaluation metric (custom_metric, maximised): it picks the best boosting round,
the median pruner watches it after every round and Optuna maximises it. Test is scored and logged, never used for
selection. TPE sampler (seed 42), median pruner (5 start-up trials, 5 warm-up rounds), 50 trials, early stopping
after 8 rounds without a better validation Gini.

Every finished trial saves its model and a JSON with its parameters, best round and train / val / test Gini to S3.
The Optuna study (sqlite) is synced to S3 after every trial, so a stopped job resumes and only runs the trials still
missing. 3.5-Results.ipynb picks the best trial from the trial JSONs.

    python 3.4.2-tune.py --model Attorney --smoke --bucket <S3_BUCKET> --data-prefix <LLM_MODEL_DATA_PREFIX> \
        --runs-base <LLM_XGB_RUNS_PREFIX>

Bucket, prefixes and region come from config.py at the repo root. 3.4.1-launch_sagemaker.py reads them and passes
them in as hyperparameters, because the training job only receives this folder.
"""
import argparse
import io
import json
import os
import shutil
import time

import boto3
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

STUDY = {"Attorney": "attorney", "Litigation": "litigation", "Severity": "severity_gini"}
NUM_CLASSES = {"Attorney": 1, "Litigation": 1, "Severity": 5}
ID_COLS = ["CLM_CVG_PK", "CLM_NUM", "SNAPSHOT_NUM", "SNAPSHOT_DAY", "N_NOTES"]
SPLITS = ["train", "val", "test"]
MAX_BIN = 256
SEED = 42


# ---------------------------------------------------------------- metrics
def binary_gini(y, p):
    return 2.0 * roc_auc_score(y, p) - 1.0


def ordinal_gini(y, proba):
    """Support-weighted ordinal Gini: Gini of P(band >= k) for k = 1..4, weighted by min(rows at or above, below)."""
    ginis, weights = [], []
    for k in range(1, proba.shape[1]):
        yk = (y >= k).astype(np.float32)
        n_pos = yk.sum()
        if 0 < n_pos < len(yk):
            ginis.append(binary_gini(yk, proba[:, k:].sum(axis=1)))
            weights.append(min(n_pos, len(yk) - n_pos))
    return float(np.average(ginis, weights=weights)) if ginis else float("nan")


def model_gini(y, pred, num_classes):
    if num_classes == 1:
        return binary_gini(y, pred) if 0 < y.sum() < len(y) else float("nan")
    return ordinal_gini(y, pred)


# ---------------------------------------------------------------- S3
class S3:
    def __init__(self, bucket, region):
        self.bucket, self.client = bucket, boto3.client("s3", region_name=region)

    def read_parquet(self, key):
        body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        return pd.read_parquet(io.BytesIO(body))

    def put(self, key, payload):
        self.client.put_object(Bucket=self.bucket, Key=key, Body=payload)

    def upload(self, local, key):
        self.client.upload_file(local, self.bucket, key)

    def download(self, key, local):
        try:
            self.client.download_file(self.bucket, key, local)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------- data
def class_weights(y, num_classes):
    if num_classes == 1:
        pos, neg = float((y == 1).sum()), float((y == 0).sum())
        return np.where(y == 1, neg / pos, 1.0), {"pos_weight": neg / pos}
    counts = np.bincount(y.astype(int), minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * counts)
    return w[y.astype(int)], {f"band_{k}": float(w[k]) for k in range(num_classes)}


def load_data(s3, data_prefix, model):
    frames = {s: s3.read_parquet(f"{data_prefix}/{model}/{s}.parquet") for s in SPLITS}
    features = [c for c in frames["train"].columns if c not in ID_COLS + ["label"]]
    assert all(list(f.columns) == list(frames["train"].columns) for f in frames.values()), "splits differ in columns"
    y = {s: f["label"].to_numpy() for s, f in frames.items()}
    X = {s: f[features].to_numpy(dtype=np.float32) for s, f in frames.items()}
    w, weights = class_weights(y["train"], NUM_CLASSES[model])
    data = {"features": features, "y": y, "weights": weights}
    data["dtrain"] = xgb.QuantileDMatrix(X["train"], label=y["train"], weight=w, max_bin=MAX_BIN)
    data["dtrain_eval"] = xgb.QuantileDMatrix(X["train"], label=y["train"], ref=data["dtrain"], max_bin=MAX_BIN)
    for s in ["val", "test"]:
        data[f"d{s}"] = xgb.QuantileDMatrix(X[s], label=y[s], ref=data["dtrain"], max_bin=MAX_BIN)
    print(f"{model}: {len(features)} features | " + " | ".join(f"{s} {len(y[s]):,} rows" for s in SPLITS)
          + " | class weights " + ", ".join(f"{k} {v:.2f}" for k, v in weights.items()), flush=True)
    return data


# ---------------------------------------------------------------- Optuna
def sample_params(trial, num_classes, device):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.3, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }
    params.update({"tree_method": "hist", "max_bin": MAX_BIN, "device": device, "seed": SEED, "verbosity": 0,
                   "disable_default_eval_metric": 1})
    if num_classes == 1:
        params["objective"] = "binary:logistic"
    else:
        params.update({"objective": "multi:softprob", "num_class": num_classes})
    return params


def make_metric(num_classes):
    name = "gini" if num_classes == 1 else "weighted_ordinal_gini"

    def metric(predt, dmat):
        y = dmat.get_label()
        p = predt if num_classes == 1 else predt.reshape(len(y), num_classes)
        return name, model_gini(y, p, num_classes)
    return name, metric


class OptunaReport(xgb.callback.TrainingCallback):
    """Reports the validation metric to Optuna after every round and stops pruned trials."""

    def __init__(self, trial, metric_name):
        self.trial, self.metric_name = trial, metric_name

    def after_iteration(self, model, epoch, evals_log):
        self.trial.report(evals_log["val"][self.metric_name][-1], epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()
        return False


def predict(booster, dmat, num_classes):
    p = booster.predict(dmat, iteration_range=(0, booster.best_iteration + 1))
    return p if num_classes == 1 else p.reshape(-1, num_classes)


def fmt_params(params):
    return ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(STUDY))
    ap.add_argument("--study", default=None)
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true", help="2 trials, at most 30 rounds, on CPU")
    ap.add_argument("--bucket", required=True, help="S3_BUCKET in config.py")
    ap.add_argument("--data-prefix", required=True, help="LLM_MODEL_DATA_PREFIX in config.py")
    ap.add_argument("--runs-base", required=True, help="LLM_XGB_RUNS_PREFIX in config.py")
    ap.add_argument("--region", default="us-east-1", help="AWS_REGION in config.py")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    study_name = args.study or STUDY[args.model]
    if args.smoke:
        args.n_trials, args.max_rounds, args.device, study_name = 2, 30, "cpu", f"{study_name}_smoke"
    device = args.device
    if device == "auto":
        device = "cuda" if xgb.build_info().get("USE_CUDA") and shutil.which("nvidia-smi") else "cpu"
    num_classes = NUM_CLASSES[args.model]
    run = f"{args.runs_base}/{study_name}"
    s3 = S3(args.bucket, args.region)
    t0 = time.time()
    print(f"model={args.model} | study={study_name} | device={device} | xgboost {xgb.__version__} | "
          f"optuna {optuna.__version__} | runs -> s3://{args.bucket}/{run}/", flush=True)

    data = load_data(s3, args.data_prefix, args.model)
    metric_name, metric = make_metric(num_classes)

    os.makedirs("/tmp/xgb", exist_ok=True)
    db_local = f"/tmp/xgb/{study_name}.db"
    if os.path.exists(db_local):
        os.remove(db_local)      # S3 holds the study; never resume from a stale local copy
    if s3.download(f"{run}/study.db", db_local):
        print("resumed study.db from S3", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", study_name=study_name, storage=f"sqlite:///{db_local}", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    def objective(trial):
        params = sample_params(trial, num_classes, device)
        t_trial = time.time()
        print(f"\n=== trial {trial.number} === {fmt_params(trial.params)}", flush=True)
        booster = xgb.train(params, data["dtrain"], num_boost_round=args.max_rounds, evals=[(data["dval"], "val")],
                            custom_metric=metric, maximize=True, early_stopping_rounds=args.patience,
                            callbacks=[OptunaReport(trial, metric_name)], verbose_eval=False)
        scores = {}
        for s, dm in (("train", data["dtrain_eval"]), ("val", data["dval"]), ("test", data["dtest"])):
            scores[f"{s}_gini"] = model_gini(data["y"][s], predict(booster, dm, num_classes), num_classes)
        best_round = booster.best_iteration + 1
        for k, v in scores.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("best_round", best_round)

        local = f"/tmp/xgb/trial_{trial.number}.ubj"
        booster.save_model(local)
        s3.upload(local, f"{run}/models/trial_{trial.number}.ubj")
        s3.put(f"{run}/trials/trial_{trial.number}.json", json.dumps(
            {"trial": trial.number, "model": args.model, "study": study_name, "metric": metric_name,
             "params": trial.params, "best_round": best_round, "scores": scores, "class_weights": data["weights"],
             "n_features": len(data["features"]), "seconds": round(time.time() - t_trial)}, indent=2).encode())
        os.remove(local)
        print(f"trial {trial.number}: best round {best_round} | Gini train {scores['train_gini']:.4f} "
              f"val {scores['val_gini']:.4f} test {scores['test_gini']:.4f} | {time.time() - t_trial:.0f} s",
              flush=True)
        print(f"  saved s3://{args.bucket}/{run}/models/trial_{trial.number}.ubj and trials/trial_{trial.number}.json",
              flush=True)
        return scores["val_gini"]

    def sync(study_, trial_):
        if trial_.state == optuna.trial.TrialState.PRUNED:
            print(f"trial {trial_.number}: pruned at round {trial_.last_step + 1}", flush=True)
        s3.upload(db_local, f"{run}/study.db")

    done = sum(t.state.is_finished() for t in study.trials)
    print(f"{done} trials already in the study, {max(args.n_trials - done, 0)} to run", flush=True)
    if args.n_trials - done > 0:
        study.optimize(objective, n_trials=args.n_trials - done, callbacks=[sync])

    states = [t.state for t in study.trials]
    best = study.best_trial
    summary = {"model": args.model, "study": study_name, "metric": metric_name, "n_trials": len(study.trials),
               "n_complete": states.count(optuna.trial.TrialState.COMPLETE),
               "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
               "best_trial": best.number, "best_val_metric": best.value, "best_round": best.user_attrs["best_round"],
               "best_params": best.params, "class_weights": data["weights"], "n_features": len(data["features"]),
               "elapsed_sec": round(time.time() - t0)}
    s3.put(f"{run}/_SUMMARY.json", json.dumps(summary, indent=2).encode())
    print(f"\nDONE: {summary['n_complete']} completed, {summary['n_pruned']} pruned | best trial {best.number} "
          f"(val {metric_name} {best.value:.4f}) | summary -> s3://{args.bucket}/{run}/_SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
