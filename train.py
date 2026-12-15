"""Run: python train.py --max-samples 12000"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)

from matcher.data import DATASET, fetch_dataset, prepare_data, split_data
from matcher.features import PairFeatures, keyword_scores


def metrics(y, prediction):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def choose_threshold(y, scores):
    # Validation only; tie break favors the threshold closest to 0.5.
    grid = np.linspace(0.05, 0.95, 91)
    return float(max(grid, key=lambda t: (f1_score(y, scores >= t, zero_division=0), -abs(t - 0.5))))


def train(args):
    path = Path(args.data) if args.data else fetch_dataset()
    raw = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    frame, summary = prepare_data(raw, args.max_samples, args.seed)
    training, validation, test = split_data(frame, args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Partitions: train={len(training)}, validation={len(validation)}, test={len(test)}", flush=True)
    features = PairFeatures(args.max_features)
    x_train = features.fit_transform(training)
    x_validation, x_test = features.transform(validation), features.transform(test)
    models = {
        "Logistic Regression": LogisticRegression(C=2.0, class_weight="balanced", max_iter=1500, random_state=args.seed),
        "Random Forest": RandomForestClassifier(n_estimators=args.trees, max_depth=24,
            min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=args.seed),
    }
    results, predictions = {}, {}
    for name in ["Keyword baseline", *models]:
        print(f"Evaluating {name}...", flush=True)
        if name == "Keyword baseline":
            val_scores, test_scores = keyword_scores(validation), keyword_scores(test)
        else:
            models[name].fit(x_train, training.target)
            val_scores = models[name].predict_proba(x_validation)[:, 1]
            test_scores = models[name].predict_proba(x_test)[:, 1]
        threshold = choose_threshold(validation.target, val_scores)
        prediction = (test_scores >= threshold).astype(int)
        predictions[name] = (prediction, test_scores)
        results[name] = {"threshold": threshold,
            "validation": metrics(validation.target, val_scores >= threshold),
            "test": metrics(test.target, prediction)}
    # Select supervised model before inspecting held-out test performance.
    selected = max(models, key=lambda name: results[name]["validation"]["f1"])
    report = {"dataset": DATASET if not args.data else "local file", "seed": args.seed,
        "data": summary, "selected_model": selected, "selection_metric": "validation F1",
        "split_strategy": "60/20/20 by distinct normalized resume; jobs may recur across splits",
        "partitions": {name: {"rows": len(part), "resumes": part.resume_group.nunique(),
            "good_matches": int(part.target.sum()), "bad_matches": int((part.target == 0).sum())}
            for name, part in [("train", training), ("validation", validation), ("test", test)]},
        "job_overlap_train_test": len(set(training.job_group) & set(test.job_group)),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "config": {"max_features": args.max_features, "trees": args.trees}, "models": results}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"features": features, "models": models, "report": report}, out / "model.joblib", compress=3)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    errors = []
    for ax, (name, (prediction, scores)) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(test.target, prediction, labels=[0, 1],
            display_labels=["Bad Match", "Good Match"], ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
        annotated = test[["pair_id", "resume", "jd", "label", "target"]].copy()
        annotated["prediction"], annotated["score"] = prediction, scores
        annotated["model"] = name
        for target, kind in [(0, "false_positive"), (1, "false_negative")]:
            subset = annotated.loc[(annotated.target == target) & (annotated.prediction != target)].head(10).copy()
            subset["error_type"] = kind
            errors.append(subset)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    pd.concat(errors, ignore_index=True).to_csv(out / "errors.csv", index=False)
    assignments = []
    for name, part in [("train", training), ("validation", validation), ("test", test)]:
        assignment = part[["pair_id", "label"]].copy()
        assignment["partition"] = name
        assignments.append(assignment)
    pd.concat(assignments).to_csv(out / "split_assignments.csv", index=False)
    print(json.dumps({name: item["test"] for name, item in results.items()}, indent=2))
    print(f"Selected: {selected}. Saved model, metrics, figures, errors, and split assignments in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Local CSV or Parquet with resume, jd, label columns")
    parser.add_argument("--max-samples", type=int, default=12000, help="0 uses all eligible pairs")
    parser.add_argument("--max-features", type=int, default=8000)
    parser.add_argument("--trees", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    if args.max_samples < 0 or (args.max_samples and args.max_samples < 50):
        parser.error("--max-samples must be 0 or at least 50")
    if args.max_features < 10 or args.trees < 1:
        parser.error("--max-features must be at least 10 and --trees at least 1")
    train(args)
