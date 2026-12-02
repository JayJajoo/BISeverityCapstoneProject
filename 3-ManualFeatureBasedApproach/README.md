# Strategy B: LLM-Extracted Feature Approach

Instead of learning from raw vectors, have a large language model read a claim's snapshot the way a senior BI
claims analyst would, and answer a fixed set of **171 domain questions**. Each answer is one constrained value
with a probability and a confidence. The answers become interpretable, auditable features for the three
models (attorney, litigation, severity).

**Why this approach:** adjusters already think in these terms (liability split, treatment type, attorney letter
received, reserve changes, and so on). Turning notes into those variables gives features a claims team can read
and challenge, and avoids the "black box" problem of embeddings.

Run in order: **3.1 → 3.2 → 3.3 → 3.4 → 3.5**. Paths come from `config.py` at the repo root.

## `3.1-Dataset-Development.ipynb`: leakage-safe snapshot datasets

- Starts with high-level pseudocode, then implements the snapshot rules (see the root README, §3.1):
  - per-model boundaries;
  - the keyword-checked margin rule;
  - the day grids from `1-EDA_Cleaned`;
  - skipping snapshots with no new notes, or with no notes at all.
- Tests: a unit check of the margin rule, the EDA sample claim, and 12 edge cases (sibling coverages with
  different outcomes, long attorney and litigation lags, events that never happened).
- Global claim-level stratified 70/15/15 split (seed 42), shared by all three targets.
- Full build: caches all notes once, then builds the three models in parallel processes and writes parquet
  batches to `{SNAPSHOT_PREFIX}/{Attorney|Litigation|Severity}/{train|val|holdout}/`.
- Output schema: `CLM_CVG_PK, CLM_NUM, SNAPSHOT_NUM, SNAPSHOT_DAY, N_NOTES, NOTE_TEXT, TARGET` (or `TARGET_BUCKET`
  for severity). `3.2` sends every one of these rows to the LLM.

## `3.2-Luna-Feature-Extraction.ipynb`: 171 answers per snapshot from `gpt-6-luna`

One self-contained notebook: the prompt, the questions, the API code and the full run are all inside it.
Each 3.1 row becomes one call to OpenAI's Decisions API (`POST /v1/decisions`, model `gpt-6-luna`).

| Section | What it does |
|---|---|
| **1. Setup** | Model, list prices ($0.10 / M input, $0.01 / M cached input, output not charged), requests in flight, paths from `config.py`. The API key comes from `OPENAI_API_KEY`. |
| **2. Developer prompt** | The rules and abbreviation list. It is the same on every call, so it is read from the prompt cache. |
| **3. Questions** | The 171 `choice` questions: A01–A59 attorney, L01–L69 litigation, S01–S43 severity, 692 allowed values in total, each with a short description. |
| **4. Functions** | Build the request, POST it with retries (backoff on 429 and 5xx), re-ask refused or invalid answers once, and turn the answers into one feature row. |
| **5. Load** | Reads the 3.1 snapshot rows and adds the claim facts (snapshot date, accident date, states, BI type). Labels are never sent. |
| **6. Sample input** | One real request in full (Attorney, day-7 snapshot, 2 notes), with the PII masked (collapsed). |
| **7. Sample output** | The real response to it, unedited: chosen value, probability per allowed value and confidence for every question, then the token usage and the cost of the call (collapsed). |
| **8. Benchmark** | 100 random train snapshots, 10 requests in flight: **6 s**. |
| **9. Projection** | From the benchmark: 1,474,075 calls at 12 in flight, **about 20 hours** and **about $9K**. |
| **10. Full run** | Every row of every model and split. One output part per input part, so the run can be stopped and restarted. Prints progress every 100,000 calls: share done, elapsed time, calls per second, ETA, cost so far and unanswered questions. |
| **11. S3 check** | Every model and split in S3 must hold exactly as many rows (and parts) as its 3.1 input; the cell stops with an error otherwise. |
| **12. Feature table** | Per row: keys, label, `<Q>` (value), `<Q>_P` (its probability), `<Q>_CONF` (confidence) for all 171 questions, plus tokens and cost. This is the XGBoost input. |

### Outputs (in S3, prefix `LLM_FEATURE_PREFIX` in `config.py`)

| Path | Content |
|---|---|
| `{Attorney,Litigation,Severity}/{train,val,holdout}/part-*.parquet` | one row per snapshot with the 171 answers, probabilities and confidences (section 10) |
| `_samples/sample_request_masked.json`, `_samples/sample_response.json` | the sample request (PII masked) and its response (section 7) |
| `_benchmark/benchmark_100.parquet`, `.json` | the 100 benchmark rows and their time, tokens and cost (section 8) |
| `_runs/run-<UTC start time>.json` | calls, time and cost of each run of section 10, and the rows skipped because they were already in S3 |

Every parquet file is read back after writing to confirm its row count.

The notes are confidential. The sample input is a real request with names, contacts, addresses, doctors, medical
details and prior claim numbers masked; the response holds only answers and probabilities. The other outputs show
only counts, tokens, time and cost.

## `3.3-Feature-Encoding.ipynb`: answers to numbers, and the final model datasets

Every one of the 171 answer columns of 3.2 is encoded by its type. The types follow the Litigation and Severity
feature tables (132 features,
checked in the notebook); attorney features no table lists follow the same rules.

| Type | Features | Encoding |
|---|---|---|
| Boolean (Yes / No) | 51 | `<Q>` = 1 for `Yes`, 0 for `No` (A08: `Proactive` = 1); a third value such as `Not represented` leaves `<Q>` empty and gets its own 0/1 column |
| Ordinal (tables: Ordinal or Numeric) | 59 | `<Q>` = rank 0, 1, 2, … from lowest to highest; off-scale values (`Not enough facts`, `Cannot tell`, …) leave the rank empty and get their own 0/1 column |
| Categorical (no order) | 61 | one-hot, one 0/1 column per value (A21's `-1`, `-99`, `disputed then agreed` included) |

`<Q>_P` and `<Q>_CONF` are kept as numbers. The encoder is **fitted on the training split only** (which values get a
0/1 column) and saved as `_encoder.json`; validation and test are transformed with it, so all splits get the same
columns. A value that never occurs in train is encoded as all 0 and counted in the log. Unanswered questions stay
empty (NaN). Every encoded part is decoded back and compared with its original answers before it is saved.

Each model's final dataset has its own features plus the ones it reuses, as listed in the feature tables:

| Model | Own | Reused | Total | Feature columns* |
|---|---|---|---|---|
| Attorney | 59 | none | 59 | 226 |
| Litigation | 69 | 12 attorney: A09, A10, A14, A17, A20, A22, A23, A33, A42, A47, A50, A52 | 81 | 447 |
| Severity | 43 | 14 attorney: A12, A17, A19, A20, A22, A25, A26, A28, A30, A33, A34, A38, A42, A52; 12 litigation: L10, L13, L14, L15, L26, L33, L36, L44, L46, L49, L54, L59 | 69 | 332 |

\* encoded answers plus each question's probability and confidence, when every value occurs in train. Each file also
has 5 id columns and `label`. Before saving, the notebook prints the shape of X and y, the claim count and the label
mix for each split, and checks the row counts, the columns, the labels and that no claim is in two splits.

| S3 output (prefixes in `config.py`) | Content |
|---|---|
| `LLM_ENCODED_PREFIX/{Model}/{split}/part-*.parquet` | the 3.2 rows with the answers encoded |
| `LLM_ENCODED_PREFIX/{Model}/_encoder.json` | the encoder fitted on that model's training split |
| `LLM_MODEL_DATA_PREFIX/{Model}/{train,val,test}.parquet` | the final training, validation and test sets per model |

## `3.4-ModelTraining/`: the three XGBoost models on SageMaker

Set up like `2-EmbeddingBasedApproach/2.3-ModelTraining`: one SageMaker job per model, each running 50 Optuna trials.

| File | What it does |
|---|---|
| `3.4.1-launch_sagemaker.py` | Runs on your machine. Reads bucket, prefixes, region and role from `config.py` and launches `3.4.2-tune.py` as a SageMaker (SDK v3 `ModelTrainer`) job. Run it once per model; `--dry-run` prints the job config. |
| `3.4.2-tune.py` | The job: loads the 3.3 datasets, runs 50 trials and saves every finished trial's model and JSON to S3. Logs each trial's hyperparameters and train / val / test Gini. |
| `requirements.txt` | Packages installed in the training container. |

```
python 3.4.1-launch_sagemaker.py --model Attorney --dry-run
python 3.4.1-launch_sagemaker.py --model Attorney
python 3.4.1-launch_sagemaker.py --model Litigation
python 3.4.1-launch_sagemaker.py --model Severity
```

| Study | Objective | Class weights | Optimised and selected on (validation) |
|---|---|---|---|
| `attorney` | `binary:logistic` | positives × neg/pos | Gini |
| `litigation` | `binary:logistic` | positives × neg/pos | Gini |
| `severity_gini` | `multi:softprob`, 5 bands | band k × train rows / (5 × rows in band k) | support-weighted ordinal Gini |

- The Gini is optimised directly: it is XGBoost's evaluation metric (`custom_metric`, maximised), so it picks the
  best boosting round, the median pruner watches it and Optuna maximises it.
- Optuna TPE (seed 42), median pruner (5 start-up trials, 5 warm-up rounds), 50 trials per model; early stopping
  after 8 rounds without a better validation Gini. Test is logged, never used for selection.
- Search space: `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`,
  `colsample_bynode`, `gamma`, `reg_lambda`, `reg_alpha`. Fixed: `hist` trees, 256 bins, at most 5,000 rounds.
- S3 output under `LLM_XGB_RUNS_PREFIX/<study>/`: `models/trial_N.ubj`, `trials/trial_N.json`, `study.db`
  (a stopped job resumes) and `_SUMMARY.json`.

## `3.5-Results/3.5.1-XGBoost-Results.ipynb`: best trial and Gini at every checkpoint

Reads every finished trial's JSON, keeps the trial with the highest validation Gini (attorney 36, litigation 43,
severity 16), loads its model and prints the train / val / test Gini at every snapshot day. Saves the results to
`xgb_gini_by_day.csv` (counts and Gini only, no claim data), which `4-ModelComparison` reads.
