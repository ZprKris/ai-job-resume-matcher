# Evaluation of the implemented project

This run used the public dataset, seed 42, a stratified 12,000-pair subset,
8,000 TF-IDF vocabulary features, and a 160-tree Random Forest. The exact
environment is in `requirements-lock.txt`; machine-readable results are in
`artifacts/metrics.json`.

Of 93,733 source pairs, 76,244 had eligible binary labels after cleaning.
The sample contains 10,824 No Fit and 1,176 Good Fit pairs. Grouped partitions
contain 7,154 training pairs (385 resumes), 2,380 validation pairs (128 resumes),
and 2,466 test pairs (129 resumes). No normalized resume appears in two
partitions. There are 348 normalized job descriptions shared by training and
test; these results do not establish generalization to unseen jobs.

| Approach | Test accuracy | Test precision | Test recall | Test F1 | Validation F1 | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword baseline | 0.664 | 0.188 | 0.620 | 0.288 | 0.282 | 0.18 |
| Logistic Regression | 0.955 | 0.827 | 0.742 | 0.782 | 0.746 | 0.69 |
| Random Forest | 0.958 | 0.871 | 0.723 | 0.790 | 0.720 | 0.48 |

Good Match is the positive class. Logistic Regression is the default because it
had the highest validation F1. Random Forest's slightly better test F1 is
reported without changing that selection. Always predicting Bad Match would
achieve approximately 89.0% test accuracy but zero Good Match recall, showing
why accuracy alone is inadequate for this dataset.

| Approach | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: |
| Keyword baseline | 1469 | 726 | 103 | 168 |
| Logistic Regression | 2153 | 42 | 70 | 201 |
| Random Forest | 2166 | 29 | 75 | 196 |

The keyword baseline predicts many false positives. Both classifiers improve
precision substantially, while still missing roughly one quarter of source
Good Fit labels. These are comparisons against dataset labels, not actual
employment outcomes. No confidence intervals or repeated-seed experiments have
been performed.

## Inspection of two exported errors

The following is an exploratory inspection of source text and model errors,
not an independently completed human label audit. IDs can be found in
`artifacts/errors.csv`.

**False positive `6c7540eb4a9d2fce`:** Logistic Regression assigns a 0.912
Good Match score, above its 0.69 threshold, to a pair labelled No Fit. The
resume emphasizes data engineering, ETL, SQL, Python, and AWS. The job is a
Software Engineer II role on an authentication team, with demonstrable Java
coding as an explicit requirement. The resume contains extensive engineering
and cloud vocabulary but does not explicitly list Java. Broad technical overlap
may mask a specific requirement; this is a plausible failure mode, not a
feature-attribution claim or a verified determination about the candidate.

**False negative `e27307e43d8d3fca`:** Logistic Regression assigns a 0.141
score to a pair labelled Good Fit. Both texts concern data analysis, relational
databases, reporting, and Oracle. The resume describes extensive SQL and data
modeling work. However, the job explicitly asks for Microsoft SSIS/SSAS/SSRS,
which are not clearly named in the resume. The result could reflect model
limitations, a strict reading of requirements, or a questionable source label.
The source label is not an independently verified judgement. Concatenated
words in the job text may also impair tokenization, but
that hypothesis has not been experimentally isolated.

## Limitations

Other limitations include AI-generated labels, exclusion of the intermediate
Potential Fit class, English word features, possible near duplicates, repeated
jobs, uncalibrated scores, and no demographic fairness audit. The app presents
predictions as estimates and explains that keyword overlap is not a verified
assessment of qualifications.
