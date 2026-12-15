# AI-Based Job Posting and Resume Matching Using NLP

FitLens is a Python / Streamlit project that estimates whether a resume–job pair
is a **Good Match** or **Bad Match**. It compares Logistic Regression, Random
Forest, and a keyword baseline, using the public
[Resume–Job Fit Dataset (Merged)](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1).

## Run locally

Python 3.11 or newer is recommended. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --max-samples 12000
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).
Training downloads the public Parquet files without an account and caches the
combined dataset in `data/resume_job.parquet`. The first run needs internet
access; subsequent training and prediction work offline. Both official source
splits are combined and repartitioned to prevent exact resume overlap. The
default run uses a reproducible, stratified subset of 12,000 eligible pairs;
`--max-samples 0` uses all eligible pairs and takes longer. Training prints
actual partition sizes and results. Metrics are computed, never hard-coded.

`requirements-lock.txt` records the exact environment used for verification.
Use `-r requirements-lock.txt` instead of `-r requirements.txt` to reproduce it
on Python 3.11. The shorter requirements file allows compatible updates.

To use a downloaded dataset instead:

```powershell
.\.venv\Scripts\python.exe train.py --data path/to/pairs.csv
```

CSV and Parquet are supported. Required columns are `resume`, `jd`, and `label`;
accepted training labels are exactly `Good Fit` and `No Fit`. `Potential Fit`
and unknown labels are excluded. `--max-features`, `--trees`, `--seed`, and
`--output` configure training. The app reads `artifacts/`, so retain that default
when training for the UI. Restart the app after retraining. Downloaded data and
raw error exports are excluded from version control. The repository includes
the trained model, metrics, confusion matrices, and split assignments from the
completed experiment. Only load joblib models you
created or trust, because pickle-based formats can execute code.

## Method and evaluation

1. Filter binary labels, missing/short texts, normalized duplicate pairs, and
   pairs with contradictory labels. Sampling preserves the eligible class ratio.
2. Partition approximately 60/20/20 by normalized resume, with a fixed seed.
   All pairs for a given resume stay in one partition. The percentages refer to
   resume groups, so row counts and class proportions can differ. Both classes
   must be present in each partition.
3. Fit a shared unigram/bigram TF-IDF vocabulary on training texts only. Build
   sparse features from resume TF-IDF, job TF-IDF, shared-term products,
   absolute differences, cosine similarity, and job keyword coverage. Interaction
   features let the linear classifier represent overlap between documents.
4. Train class-weighted Logistic Regression and Random Forest on identical
   features and partitions. The baseline divides shared non-stopword job tokens
   by the number of distinct non-stopword job tokens.
5. Choose each approach's decision threshold on validation F1 over 0.05–0.95.
   Select the supervised model with the highest validation F1 (ties favor
   Logistic Regression). The baseline remains a comparator. No model is refit
   on validation/test data, and no test metric determines model selection.
6. Report test accuracy, precision, recall, positive-class F1, and confusion
   matrices with fixed class order `[Bad Match, Good Match]`. Export false
   positives and false negatives for qualitative analysis.

Repeated jobs may appear in training and test. This evaluation measures
generalization to unseen resumes, not to unseen job descriptions. Exact text
normalization does not eliminate near duplicates. All source domain metadata
is excluded from classifier inputs. Model scores are uncalibrated and should
not be interpreted as hiring probabilities. A vocabulary model cannot reliably
reason about negation, experience duration, education equivalence, or synonyms.

## Outputs and error analysis

Training writes these files to `artifacts/`:

| File | Purpose |
| --- | --- |
| `model.joblib` | Fitted vectorizer, both classifiers, thresholds, and metadata |
| `metrics.json` | Validation/test metrics, confusion counts, configuration, versions, data counts |
| `confusion_matrices.png` | Three confusion matrices generated with matplotlib |
| `errors.csv` | Up to ten false positives and ten false negatives per approach, with full texts |
| `split_assignments.csv` | Pair hashes, labels, and reproducible partition membership |

Some dataset labels/examples are AI generated and have not been independently
verified. Evaluation measures agreement with those source labels.

The app exposes evaluation metrics and example errors. `RESULTS.md` discusses
one false positive and one false negative from the saved run. The proposed
explanations are exploratory interpretations of those examples.

Training overwrites output files. Changes based on test errors require a new
untouched holdout for an independent evaluation.

## Privacy and intended use

The application processes pasted text in memory, sends no text to external AI
services, and does not write submissions to files. A hosted app processes text
on its server. Remove contact information before pasting, and run locally for
sensitive documents. Cached model resources contain public training artifacts,
not user inputs. Exported error files contain source dataset text.

This is a job-seeker research aid, not an automated hiring or eligibility
system. It has not been audited for demographic fairness or validated against
actual hiring outcomes. Excluding uncertain labels narrows the task and can
overstate how clear real-world decisions are. Check the dataset's source terms
before redistributing its content; the project does not grant a separate dataset
license.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover label filtering and conflicting duplicates, disjoint reproducible
resume partitions, training-only vocabulary, pair interactions, baseline edge
cases, and invalid inputs. Dependencies for a tested environment can be captured
with `python -m pip freeze`; retrain artifacts when changing scikit-learn versions.

Project files: `app.py` (interface), `train.py` (training and evaluation),
`matcher/data.py` (download, cleaning, splitting), `matcher/features.py` (NLP
features), and `tests/test_pipeline.py` (pipeline checks).

See `RESULTS.md` for the completed 12,000-pair run, confusion counts, and
inspection of a false positive and a false negative. Its results describe that
specific run; retraining can overwrite the artifacts.
