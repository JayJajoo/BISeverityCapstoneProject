"""
Launch the Optuna XGBoost tuning (3.4.2-tune.py) for ONE model as a SageMaker training job (SageMaker SDK v3
ModelTrainer). Run it 3 times, once per model; each job runs its 50 trials on its own instance and writes every
trial's model and scores to S3.

    python 3.4.1-launch_sagemaker.py --model Attorney   --dry-run      # print the job config, launch nothing
    python 3.4.1-launch_sagemaker.py --model Attorney
    python 3.4.1-launch_sagemaker.py --model Litigation
    python 3.4.1-launch_sagemaker.py --model Severity
"""
import argparse
import os
import sys

import boto3
from sagemaker.core import image_uris
from sagemaker.core.helper.session_helper import Session
from sagemaker.train import ModelTrainer
from sagemaker.core.training.configs import SourceCode, Compute
from sagemaker.core.shapes.shapes import StoppingCondition, OutputDataConfig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))   # repo root
from config import AWS_REGION as REGION, SAGEMAKER_ROLE_ARN as ROLE, S3_BUCKET as BUCKET  # noqa: E402
from config import LLM_MODEL_DATA_PREFIX, LLM_XGB_RUNS_PREFIX as RUNS_BASE  # noqa: E402

STUDY = {"Attorney": "attorney", "Litigation": "litigation", "Severity": "severity_gini"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(STUDY))
    ap.add_argument("--study", default=None)
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=5000)
    ap.add_argument("--instance-type", default="ml.g5.4xlarge")
    ap.add_argument("--volume-size", type=int, default=100, help="EBS GB")
    ap.add_argument("--max-run", type=int, default=0, help="job wall-clock cap (s); 0 = account max (5d)")
    ap.add_argument("--pytorch-version", default="2.3", help="training image; the job installs xgboost itself")
    ap.add_argument("--role", default=ROLE)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    study_name = args.study or STUDY[args.model]
    image = image_uris.retrieve(framework="pytorch", region=REGION, version=args.pytorch_version,
                                image_scope="training", instance_type=args.instance_type, py_version="py311")
    run_prefix = f"{RUNS_BASE}/{study_name}"
    out_path = f"s3://{BUCKET}/{run_prefix}/_sm_job"

    source = SourceCode(source_dir=HERE, entry_script="3.4.2-tune.py", requirements="requirements.txt")
    compute = Compute(instance_type=args.instance_type, instance_count=1, volume_size_in_gb=args.volume_size)
    stop = StoppingCondition(max_runtime_in_seconds=args.max_run or 432000)
    hp = {"model": args.model, "study": study_name, "n-trials": args.n_trials, "patience": args.patience,
          "max-rounds": args.max_rounds, "device": "auto",
          "bucket": BUCKET, "data-prefix": LLM_MODEL_DATA_PREFIX, "runs-base": RUNS_BASE, "region": REGION}

    print("=== SageMaker v3 XGBoost tuning job ===")
    print(f"  model     : {args.model} (selected on validation Gini)")
    print(f"  image     : {image}")
    cap_txt = "NO CAP (5d account max)" if not args.max_run else f"{args.max_run / 3600:.0f}h"
    print(f"  instance  : {args.instance_type} x1 | EBS {args.volume_size} GB | time cap {cap_txt}")
    print(f"  study     : {study_name} | n_trials {args.n_trials} | rounds <= {args.max_rounds} patience {args.patience}")
    print(f"  data <-   : s3://{BUCKET}/{LLM_MODEL_DATA_PREFIX}/{args.model}/{{train,val,test}}.parquet")
    print(f"  runs ->   : s3://{BUCKET}/{run_prefix}/")
    print(f"  hp        : {hp}")
    if args.dry_run:
        print("dry-run: validated config, not launching.")
        return

    sess = Session(boto_session=boto3.Session(region_name=REGION), default_bucket=BUCKET,
                   default_bucket_prefix=f"{run_prefix}/_sm_code")
    trainer = ModelTrainer(
        training_image=image,
        role=args.role,
        source_code=source,
        compute=compute,
        stopping_condition=stop,
        output_data_config=OutputDataConfig(s3_output_path=out_path),
        hyperparameters=hp,
        environment={"PYTHONUNBUFFERED": "1"},
        base_job_name=f"{args.model.lower()}-xgb-{study_name.replace('_', '-')}",
        sagemaker_session=sess,
    )
    trainer.train(wait=False)
    print("launched. trial models, trial JSONs, study.db and _SUMMARY.json appear under the runs/ path as trials finish.")


if __name__ == "__main__":
    main()
