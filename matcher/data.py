"""Download and clean the public data, without Hugging Face credentials."""
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

DATASET = "med2425/resume-job-fit-merged-v1"
LABELS = {"Good Fit": 1, "No Fit": 0}


def fetch_dataset(destination=Path("data/resume_job.parquet")):
    destination = Path(destination)
    if destination.exists():
        return destination
    endpoint = f"https://datasets-server.huggingface.co/parquet?dataset={DATASET}"
    with urllib.request.urlopen(endpoint, timeout=120) as response:
        manifest = json.load(response)
    files = manifest.get("parquet_files", [])
    if not files:
        raise ValueError("The dataset API returned no Parquet files. Use --data with a local CSV or Parquet file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, item in enumerate(files):
        shard = destination.parent / f"download_{i}.parquet"
        print(f"Downloading {item['split']} shard {i + 1}/{len(files)}", flush=True)
        # A timeout prevents an interrupted connection from hanging indefinitely.
        with urllib.request.urlopen(item["url"], timeout=180) as response, shard.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        frame = pd.read_parquet(shard)
        frame["original_split"] = item["split"]
        frames.append(frame)
        shard.unlink()
    pd.concat(frames, ignore_index=True).to_parquet(destination, index=False)
    return destination


def normalized(text):
    return " ".join(text.lower().split())


def prepare_data(frame, max_samples=12000, seed=42):
    required = {"resume", "jd", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Dataset must contain columns: {', '.join(sorted(required))}")
    raw_count = len(frame)
    frame = frame.loc[frame.label.isin(LABELS)].dropna(subset=["resume", "jd"]).copy()
    for col in ("resume", "jd"):
        frame[col] = frame[col].astype(str).str.strip()
    frame = frame.loc[(frame.resume.str.len() >= 20) & (frame.jd.str.len() >= 20)].copy()
    frame["resume_group"] = frame.resume.map(normalized)
    frame["job_group"] = frame.jd.map(normalized)
    # Conflicting labels for an identical pair cannot provide a reliable target.
    conflicts = frame.groupby(["resume_group", "job_group"]).label.transform("nunique") > 1
    conflict_rows = int(conflicts.sum())
    frame = frame.loc[~conflicts].drop_duplicates(["resume_group", "job_group"]).copy()
    eligible_count = len(frame)
    frame["target"] = frame.label.map(LABELS).astype(int)
    if frame.target.nunique() != 2 or frame.target.value_counts().min() < 5:
        raise ValueError("Need at least five valid examples of each binary label.")
    if max_samples and len(frame) > max_samples:
        frame, _ = train_test_split(frame, train_size=max_samples, stratify=frame.target, random_state=seed)
    frame["pair_id"] = [hashlib.sha256((r + "\0" + j).encode()).hexdigest()[:16]
                        for r, j in zip(frame.resume_group, frame.job_group)]
    return frame.reset_index(drop=True), {
        "raw_rows": raw_count, "conflicting_rows_removed": conflict_rows,
        "eligible_unique_binary_pairs": eligible_count, "sampled_rows": len(frame),
        "class_counts": frame.label.value_counts().to_dict(),
    }


def split_data(frame, seed=42):
    # Recombine source splits because exact resumes recur across original splits.
    def split(part, size, random_state):
        for attempt in range(30):
            splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=random_state + attempt)
            a, b = next(splitter.split(part, groups=part.resume_group))
            left, right = part.iloc[a].copy(), part.iloc[b].copy()
            if left.target.nunique() == right.target.nunique() == 2:
                return left, right
        raise ValueError("Cannot create grouped partitions containing both classes. Supply more distinct resumes.")
    if frame.resume_group.nunique() < 10:
        raise ValueError("Need at least ten distinct resumes for grouped train/validation/test splits.")
    train, remaining = split(frame, 0.4, seed)
    validation, test = split(remaining, 0.5, seed + 100)
    return train, validation, test
