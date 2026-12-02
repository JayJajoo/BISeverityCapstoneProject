# Predicting Bodily Injury (BI) Severity, Litigation Risk & Attorney Involvement from Adjuster Notes

**Author:** Jay Jajoo · Northeastern University capstone (Fall 2026)
**Sponsor:** a New England auto insurer

---

## 1. The problem

When an auto accident causes an injury, the insurer has to judge early how expensive the claim will be and
whether it will turn into a lawsuit. Today that judgment comes from an adjuster reading free-text claim notes
by hand. This project predicts three outcomes **from the adjuster notes alone, as they stood on a given day**:

| # | Target | Question | Type | Source column |
|---|---|---|---|---|
| 1 | **Attorney** | Will the claimant hire a lawyer? | binary | `ATTNY_FLG` |
| 2 | **Litigation** | Will the claim become a lawsuit instead of a negotiated settlement? | binary | `LITIG_FLG` |
| 3 | **Severity** | Which cost band will the claim close in? `$0–2.5K`, `$2.5–10K`, `$10–25K`, `$25–100K`, `$100K+` | 5-class ordinal | `SEV_BUCKET` (0–4) |

Early, accurate flags let an insurer fast-track low-risk claims and send high-risk ones to legal review sooner.

**What this project adds.** Prior work uses either note embeddings (Fursov et al., 2019) or LLM-extracted
structure (Li et al., 2025) for insurance claims. This project compares **both strategies head-to-head with
the same snapshot rules, targets and split**, for attorney involvement, litigation and BI severity.

---

## 2. Data

| Item | Size |
|---|---|
| Adjuster notes (`BI_Notes`, 16 CSV batches) | **4,645,819 notes** across **138,233 claims** |
| BI coverages, claim years 2015–2022 (`BI-Coverage-ALL-2015_2022.parquet`) | 169,322 coverages (167,726 closed) |
| Endpoint tables (`Endpoint-Attorney`, `Endpoint-Litigation`, `Endpoint-Severity`) | one row per coverage (`CLM_CVG_PK`) |

- **Grain:** notes are keyed by claim (`CLAIM_NUM`); targets are keyed by coverage (`CLM_CVG_PK`). One claim can
  have several coverages (one per injured party), and they share the same notes.
- **Notes:** adjuster shorthand (`COVG`, `LIAB`, `RES`, `POA`, ...) mixed with free text and HTML. Median note is
  46 words, but a claim's full history is long (median 26 notes per claim, about 1.4 years from first to last note).
- **Base rates (coverage level):** attorney about 44%, litigation about 7%, severity buckets about
  60% / 16% / 12% / 8% / 3%.

---

## 3. Overall approach

```mermaid
flowchart LR
    A[Raw adjuster notes<br/>+ target tables] --> B[1 EDA<br/>sets the day grids]
    A --> D[Strategy A: note embeddings<br/>2.1 dataset → 2.2 embed → 2.3 train<br/>→ 2.4 artifacts → 2.5 results]
    A --> E[Strategy B: LLM features<br/>3.1 snapshots → 3.2 gpt-6-luna → 3.3 encode<br/>→ 3.4 train XGBoost → 3.5 results]
    B --> D
    B --> E
    D --> F[4 Model comparison<br/>same checkpoints, same split:<br/>Gini by checkpoint]
    E --> F
```

Both strategies build their rows with the same snapshot rules (§3.1) and the same claim-level split
algorithm and seed (§3.2). Strategy A builds them in `2.1-DatasetDevelopment`, Strategy B in
`3.1-Dataset-Development.ipynb`; the row counts match exactly.

### 3.1 Framing: predict at a point in time, never after the event

A model is only useful if it predicts *before* the attorney is hired, the suit is filed or the claim closes.
So every training row is a **snapshot**: the claim's notes as they stood on day *d* after the claim opened.

- **Day grids** (days after `CLM_OPEN_DT`), denser early because attorney involvement happens fast
  (median 31 days) and litigation slowly (median 666 days):
  - Attorney: `1, 7, 15, 30, 60, 90, 180, 365, 730, 1095`
  - Litigation: `1, 90, 180, 270, 365, 540, 730, 810, 900, 1095, 1460`
  - Severity: `1, 90, 180, 270, 365, 540, 730, 810, 900, 1095, 1460, 1825`
- **Boundary per coverage:** the event date if the event happened (`ATTNY_DT` / `LITIG_DT`), otherwise the
  coverage close date; for severity, `LAST_CLOSE_DT`. Snapshots stop once a cutoff reaches the boundary.
- **Leakage margin:** only notes strictly before the boundary are kept. If no note falls exactly on the
  boundary, the last kept note is also dropped **if it mentions the event** (keyword check, e.g. "LOR",
  "attorney", "summons", "settlement"), since the event date in the system often lags the note.
- Snapshots with no new notes, and snapshots with 0 notes, are skipped.

### 3.2 Train / validation / holdout split

One **global, claim-level, stratified 70/15/15 split**, shared by all three targets and both strategies.
Stratified on `ORG_GROUP_NAME` + `POL_STATE` + `LOSS_YEAR` + `ATTNY_FLG` + `LITIG_FLG` + `SEV_BUCKET`.
Splitting by claim (not by coverage or snapshot) keeps shared note text from leaking across splits.

| Split | Claims | Attorney rows | Litigation rows | Severity rows |
|---|---|---|---|---|
| train / val / holdout | 81,212 / 17,418 / 17,267 | 466,090 total | 388,956 total | 619,029 total |

### 3.3 Two feature strategies

| | **A. Note embeddings** (`2-EmbeddingBasedApproach/`) | **B. LLM-extracted features** (`3-ManualFeatureBasedApproach/`) |
|---|---|---|
| How features are made | Each note becomes 1,536 numbers (`gte-Qwen2-1.5B-instruct`); a coverage's notes are summarized 8 ways at each checkpoint (mean, max, min, sum, max÷min, max−min, first÷last, first−last) | `gpt-6-luna` (OpenAI Decisions API) answers 171 fixed questions at each checkpoint; each answer is an allowed value with a probability and a confidence |
| Model | `CutoffNet` neural network (one encoder per summary → fusion → MLP) | XGBoost on the encoded answers (binary 0/1, ordinal ranks, one-hot) |
| Tuning | Optuna, 50 trials per model, on SageMaker, selected on the validation Gini | the same: Optuna, 50 trials per model, on SageMaker, selected on the validation Gini |
| Strengths | No hand-written rules; keeps everything in the notes, including shorthand; one run feeds all three targets | Every feature is a readable answer to a plain question, so a flag comes with reasons an adjuster can check |
| Weaknesses | Hard to explain why a claim scores high; relies on a general-purpose model | Only captures what we ask about; prompt design takes effort; answer quality must be checked |
| Cost | One GPU pass over 4.65M notes (about 16 hours, about $88) | One LLM call per checkpoint, about 1.5M calls, about 20 hours, about $9K |

### 3.4 Evaluation

- **Gini = 2·AUC − 1**, the standard ranking metric for insurance scores. Triage is a ranking problem; Gini needs no
  threshold and is not fooled by rare events (only about 7% of coverages end in a lawsuit, so always predicting "no
  lawsuit" is 93% accurate but has Gini 0).
- **Severity:** one five-band model scored as four yes/no splits at the band boundaries (band 4 vs rest, 3–4 vs
  rest, 2–4 vs rest, 1–4 vs band 0), each by P(band ≥ k). The **severity Gini** is their average weighted by each
  split's smaller group, so the thin band-4 split cannot swing it.
- **Gini at every checkpoint** on test: how early a useful signal appears, which is the business question.
  Checkpoints with fewer than 100 test events are flagged as unreliable.
- **Deciles:** at a checkpoint, coverages are sorted by score and cut into ten equal groups (D1 = riskiest).
  Success test: the riskiest 20% should hold at least 40% of the coverages that end up with the event.
- **Selection uses validation only.** Test is scored once, for reporting.

---

## 4. Results

### 4.1 Note embeddings (neural network)

| Model | Best trial | Train Gini | Val Gini | Test Gini (all rows) | Test Gini (last snapshot) |
|---|---|---|---|---|---|
| Attorney | 42 | 0.426 | 0.334 | 0.326 | 0.407 |
| Litigation | 24 | 0.554 | 0.479 | 0.488 | 0.697 |
| Severity (weighted Gini) | 23 | 0.651 | 0.537 | 0.546 | 0.730 |

Severity on test, by band split: band 4 vs rest 0.60, bands 3–4 0.56, bands 2–4 0.54, bands 1–4 vs band 0 0.54;
weighted average 0.55. Validation and test agree within 0.01 for all three models.

### 4.2 LLM features (XGBoost)

Best trials by validation Gini: attorney 36, litigation 43, severity 16 (`3.5-Results`).

### 4.3 Head to head: test Gini at every checkpoint

| Day | Attorney emb | Attorney LLM | Litigation emb | Litigation LLM | Severity emb | Severity LLM |
|---|---|---|---|---|---|---|
| 1 | 0.239 | 0.192 | 0.311 | 0.271 | 0.225 | 0.267 |
| 7 | 0.272 | 0.204 | – | – | – | – |
| 15 | 0.273 | 0.215 | – | – | – | – |
| 30 | 0.315 | 0.267 | – | – | – | – |
| 60 | 0.406 | 0.361 | – | – | – | – |
| 90 | 0.459 | 0.373 | 0.418 | 0.304 | 0.525 | 0.450 |
| 180 | 0.501 | 0.516 | 0.469 | 0.358 | 0.580 | 0.510 |
| 270 | – | – | 0.469 | 0.435 | 0.592 | 0.470 |
| 365 | 0.599 | 0.482 | 0.450 | 0.442 | 0.596 | 0.560 |
| 540 | – | – | 0.466 | 0.413 | 0.587 | 0.560 |
| 730 | 0.556 | 0.499 | 0.505 | 0.476 | 0.591 | 0.560 |
| 810 | – | – | 0.460 | 0.455 | 0.592 | 0.550 |
| 900 | – | – | 0.454 | 0.423 | 0.580 | 0.560 |
| 1,095 | 0.719* | 0.667* | 0.407* | 0.402* | 0.604 | 0.600 |
| 1,460 | – | – | 0.167* | 0.110* | 0.589 | 0.550 |
| 1,825 | – | – | – | – | 0.552 | 0.550 |

\* fewer than 100 test events, not reliable. "–" means the day is not on that target's grid.

![Train, validation and test Gini at every checkpoint, both strategies](4-ModelComparison/figures/gini_by_day_train_val_test_both.png)

![Test Gini at every checkpoint, both strategies](4-ModelComparison/figures/test_gini_head_to_head.png)

- **Both strategies rise as notes accumulate.** Attorney involvement needs a few weeks of notes; embeddings reach
  0.41 by day 60 and 0.46 by day 90. Litigation is informative by day 90 (0.42) and stays near 0.45–0.51 through
  day 900. Severity is the strongest target, passing 0.5 by day 90 and holding near 0.6 after that.
- **LLM features trail embeddings by about 6 Gini points for attorney** (ahead at day 180), **5 for litigation**
  (level at days 365 and 810) and **4 for severity** (ahead at day 1, 0.27 vs 0.22; level at days 1,095 and 1,825).
  The gaps are largest in the first months; the biggest severity gap is at day 270 (0.47 vs 0.59).
- **Both generalize:** validation tracks test closely for all six models. Train sits above test for both.

### 4.4 Rankings worth acting on (embedding models, test)

| Litigation, day 180 | Score range | Rows | Lawsuits | Lawsuit rate | Share of lawsuits | Cumulative | Lift |
|---|---|---|---|---|---|---|---|
| D1 (riskiest) | 0.79–0.85 | 790 | 320 | 40.5% | 21.3% | 21.3% | 2.13× |
| D2 | 0.76–0.79 | 789 | 289 | 36.6% | 19.2% | 40.5% | 1.92× |
| D3 | 0.72–0.76 | 789 | 224 | 28.4% | 14.9% | 55.4% | 1.49× |
| D4 | 0.68–0.72 | 789 | 180 | 22.8% | 12.0% | 67.4% | 1.20× |
| D5 | 0.61–0.68 | 789 | 155 | 19.6% | 10.3% | 77.7% | 1.03× |
| D6 | 0.53–0.61 | 789 | 134 | 17.0% | 8.9% | 86.6% | 0.89× |
| D7 | 0.41–0.53 | 789 | 101 | 12.8% | 6.7% | 93.3% | 0.67× |
| D8 | 0.21–0.41 | 789 | 54 | 6.8% | 3.6% | 96.9% | 0.36× |
| D9 | 0.10–0.21 | 789 | 33 | 4.2% | 2.2% | 99.1% | 0.22× |
| D10 (safest) | 0.05–0.10 | 789 | 13 | 1.6% | 0.9% | 100.0% | 0.09× |
| All | 0.05–0.85 | 7,891 | 1,503 | 19.0% | 100% | | 1.00× |

Scores rank risk but are not probabilities: the models were trained with class weights.

- At day 180 the riskiest litigation decile is litigated at 40.5% against 19.0% overall (2.1×); the top two deciles
  hold 41% of the lawsuits and the bottom three under 7%.
- At day 180 the top two severity deciles hold 51% of the claims that end above $25K, and the top attorney decile
  has a 75% attorney rate against 13% in the bottom one.
- Movement between checkpoints adds a second signal: coverages that climb two or more deciles since their previous
  checkpoint end in a lawsuit 23% of the time and above $25K 19% of the time, against 5% and 7% for coverages that
  never climb. For attorney involvement the current decile matters more (44% for climbers).

---

## 5. Conclusions

**What we found**
1. **Adjuster notes can warn early,** within the first 90 days, which claims will get a lawyer, a lawsuit or a large
   payout: by day 90 the embedding models reach a test Gini of 0.46 (attorney), 0.42 (litigation) and 0.53
   (severity).
2. **Turning the notes into plain questions works almost as well** as the embedding approach, trailing by about 6, 5
   and 4 Gini points, and it shows the reasons behind every flag.
3. **The results held up on claims the models had never seen:** validation and test agree for every model.

**How deciles help the sponsor**
- **A.** At each checkpoint, sort open claims from riskiest to safest so adjusters look at the riskiest 10% first.
- **B.** A claim that suddenly climbs two or more risk deciles deserves a second look.
- **C.** The safest claims can be fast-tracked with very little risk: the bottom three litigation deciles at day 180
  hold under 7% of the lawsuits.

**Success criteria.** The models generalize (all six). The signal arrives early, before the outcome is obvious
(litigation and severity by day 90, attorney between days 60 and 90). The ranking is worth acting on: for
litigation and severity the riskiest 20% hold at least 40% of the events. Attorney involvement falls short of that
test only because 40% of its rows are positive, so the riskiest fifth can hold at most about half of them; its top
decile is still 75% against 13%.

**Sponsor view.** The sponsor is satisfied with the LLM-generated features, which are much more explainable than
embeddings, and sees them as the more actionable approach even though embeddings score slightly higher.

**Limitations.** The models overfit, scoring higher on training data than on new claims. Notes carry no coverage
key, so coverages on the same claim share the same notes. Attorney involvement is the weakest target, late
checkpoints rest on few claims, results may change with a different embedding model or LLM, and all data comes from
one insurer.

**Future scope.** Prune the LLM features using their SHAP scores, retrain the models, and keep refining them from
there.

---

## 6. Repository layout

```
.
├── README.md                          ← this file
├── config.py                          ← all paths and storage settings (edit before running)
├── requirements.txt                   ← Python dependencies
├── .gitignore                         ← keeps confidential data and outputs out of git
├── 1-EDA_Cleaned.ipynb                ← exploratory data analysis (sets the day grids)
├── 2-EmbeddingBasedApproach/          ← Strategy A: note embeddings → neural net
│   ├── README.md
│   ├── 2.1-DatasetDevelopment/        ← 2.1.1 keyword registry, 2.1.2 global split, 2.1.3 cutoff datasets
│   ├── 2.2-Embedding/                 ← 2.2.1 note preparation, 2.2.2 embedding inference (notebooks)
│   ├── 2.3-ModelTraining/             ← 2.3.1 SageMaker launcher, 2.3.2 Optuna tuning, CutoffNet + training loop
│   ├── 2.4-ModelArtifacts/            ← best checkpoint per study + dataset / split / study manifests
│   └── 2.5-Results/                   ← 2.5.1 results notebook (Gini by day, confusion, decile tables), figures
├── 3-ManualFeatureBasedApproach/      ← Strategy B: LLM-extracted features → XGBoost
│   ├── README.md
│   ├── 3.1-Dataset-Development.ipynb  ← leakage-safe snapshot datasets (note text) + global split
│   ├── 3.2-Luna-Feature-Extraction.ipynb ← 171 answers per snapshot from gpt-6-luna (1.47M calls, about 20 h, about $9K)
│   ├── 3.3-Feature-Encoding.ipynb     ← answers to numbers (fitted on train), final train / val / test per model
│   ├── 3.4-ModelTraining/             ← 3.4.1 SageMaker launcher, 3.4.2 Optuna XGBoost tuning (50 trials per model)
│   └── 3.5-Results/                   ← 3.5.1 best trial per model, Gini at every checkpoint (xgb_gini_by_day.csv)
└── 4-ModelComparison/                 ← both strategies side by side
    ├── README.md
    ├── 4.1-Model-Comparison.ipynb     ← test Gini at every checkpoint with the gap, both figures
    └── figures/
```

### Notebooks

**`1-EDA_Cleaned.ipynb`: exploratory data analysis**
- Two worked example claims (one with attorney and litigation), printed note by note with a plain-English
  walkthrough, to show what the notes contain and where the attorney and litigation dates fall.
- Corpus-wide statistics over all 4.65M notes: words and characters per note, notes per claim, claim duration,
  gaps between notes, note volume per year, top words and a word cloud.
- Target analysis: attorney and litigation rate and severity mix by claim-open year, by severity bucket, by
  `ORG_GROUP_NAME` (Direct vs. Independent) and by loss state.
- Time to event: days from claim open to attorney, to litigation and to close. These results set the day grids
  used in `3.1-Dataset-Development`.

**`3-ManualFeatureBasedApproach/3.1-Dataset-Development.ipynb`: snapshot dataset construction (Strategy B)**
- Starts with high-level pseudocode, then implements the rules in §3.1: per-model boundaries, keyword-checked margin rule, day grids, dedup and 0-note skip.
- Unit check of the margin rule, a test on the EDA sample claim and on 12 edge cases (sibling coverages with
  different outcomes, long attorney and litigation lags, events that never happened).
- Global claim-level stratified split (§3.2).
- Full build: caches all notes once, then runs the three models in parallel processes and writes parquet batches
  to `{SNAPSHOT_PREFIX}/{Attorney|Litigation|Severity}/{train|val|holdout}/`.
- Output schema: `CLM_CVG_PK, CLM_NUM, SNAPSHOT_NUM, SNAPSHOT_DAY, N_NOTES, NOTE_TEXT, TARGET` (or
  `TARGET_BUCKET` for severity).

---

## 7. How to reproduce

**Run order:** `1-EDA_Cleaned` (optional), then either strategy (the two are independent), then the comparison.
- **Strategy A** (`2-EmbeddingBasedApproach/`, one folder per step): `2.1-DatasetDevelopment/2.1.1-build_keyword_registry.py`
  → `2.1.2-assign_global_splits.py` → `2.2-Embedding/2.2.1` → `2.2.2` → `2.1-DatasetDevelopment/2.1.3-build_cutoff_dataset.py` →
  `2.3-ModelTraining/2.3.1-launch_sagemaker.py` (once per study) → `2.5-Results/2.5.1-Results-Visualization.ipynb`.
- **Strategy B** (`3-ManualFeatureBasedApproach/`): `3.1-Dataset-Development.ipynb` → `3.2-Luna-Feature-Extraction.ipynb` → `3.3-Feature-Encoding.ipynb` →
  `3.4-ModelTraining/3.4.1-launch_sagemaker.py` (once per model) → `3.5-Results/3.5.1-XGBoost-Results.ipynb`.
- **Comparison:** `4-ModelComparison/4.1-Model-Comparison.ipynb`, after both strategies.

**Environment**
- Python 3.12; `pandas`, `numpy`, `pyarrow`, `matplotlib`, `wordcloud`, `boto3`, `scikit-learn`
- Strategy A: `torch`, `optuna`, `orjson`, `sagemaker` (SDK v2 for the `2.2.2` endpoint, SDK v3 `ModelTrainer` for
  `2.3.1-launch_sagemaker.py`). The endpoint pins `transformers==4.51.3` and `sentence-transformers==5.7.0`
- Strategy B: `httpx` and an OpenAI API key in `OPENAI_API_KEY` (Decisions API, model `gpt-6-luna`); `xgboost` and
  `optuna` (installed in the SageMaker job from `3.4-ModelTraining/requirements.txt`)
- Compute used: `3.1-Dataset-Development` on a 16-core, 54 GB RAM machine (about 15 min for all three models); `2.2.2`
  on 4 × `ml.g5.xlarge` (about 16 h, about $88); embedding tuning on one `ml.g5.4xlarge` per model (2.3 to 5.8 h per
  model); `3.2` about 1.5M Decisions API calls (about 20 h with 12 in flight, about $9K); XGBoost tuning on one
  SageMaker instance per model

**Before running:** edit **`config.py`** (the only file with paths): local data folders, S3 bucket and prefixes,
AWS region and SageMaker role ARN. Every notebook and script imports its paths from it. Install packages with
`pip install -r requirements.txt`.

**Determinism:** all sampling, splitting and tuning uses `seed=42` (`numpy.random.default_rng`, `torch.manual_seed`,
the Optuna TPE sampler, XGBoost).

---

## 8. Attribution

All code, dataset design, prompts and analysis in this repository are my own work. External components are
used as tools and are credited here:

- Embedding model: `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (Hugging Face), served with the AWS Hugging Face DLC.
- Feature extraction: `gpt-6-luna` through OpenAI's Decisions API.
- Libraries: pandas, NumPy, PyTorch, XGBoost, Optuna, scikit-learn, sentence-transformers, httpx, boto3, SageMaker SDK.

**References**
- Fursov, I. et al. (2019). *Sequence embeddings help to identify fraudulent cases in healthcare insurance.* arXiv:1910.03072.
- Li, D., Jin, Z., Qian, L., & Yang, H. (2025). Textual analysis of insurance claims with large language models. *Journal of Risk and Insurance*, 92, 505–537.
- Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD 2019*, 2623–2631.
- Frees, E. W., Meyers, G., & Cummings, A. D. (2011). Summarizing insurance scores using a Gini index. *JASA*, 106(495), 1085–1098.
- Li, Z. et al. (2023). Towards general text embeddings with multi-stage contrastive learning. arXiv:2308.03281.
- OpenAI (2026). Decisions API guide. https://developers.openai.com/api/docs/guides/decisions
