"""Evaluate supervised traffic classification using separate network-flow CSVs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

_EXCLUDED = {
    "label",
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp",
    "source port",
    "src port",
    "destination port",
    "dst port",
    "similarhttp",
    "simillarhttp",
    "inbound",
}


def read_flows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        columns = [name.strip() for name in header]
        if len({name.casefold() for name in columns}) != len(columns):
            raise ValueError(f"{path}: duplicate column names after normalization")
        if not columns or any(not name for name in columns):
            raise ValueError(f"{path}: missing or empty column header")
        for row in reader:
            if row and len(row) != len(columns):
                raise ValueError(
                    f"{path}: wrong number of fields near line {reader.line_num}"
                )
        stream.seek(0)
        frame = pd.read_csv(stream, dtype=str, keep_default_na=False, index_col=False)
    frame.columns = columns
    if frame.empty:
        raise ValueError(f"{path}: no flow records")
    matching = [name for name in frame if name.casefold() == "label"]
    if not matching or frame[matching[0]].str.strip().eq("").any():
        raise ValueError(f"{path}: expected a nonempty Label value on every row")
    return frame.rename(columns={matching[0]: "Label"})


def numeric_values(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def training_features(frame):
    features = {}
    for name in frame:
        lower = name.casefold()
        if lower in _EXCLUDED or lower.startswith("unnamed:"):
            continue
        raw = frame[name].str.strip()
        observed = raw.mask(
            raw.str.lower().isin(
                {
                    "",
                    "nan",
                    "na",
                    "null",
                    "inf",
                    "-inf",
                    "+inf",
                    "infinity",
                    "-infinity",
                    "+infinity",
                }
            )
        )
        parsed = numeric_values(observed)
        if parsed.notna().any() and not (observed.notna() & parsed.isna()).any():
            features[name] = parsed
    if not features:
        raise ValueError("No usable numeric flow features in the training CSV")
    return pd.DataFrame(features)


def labels_for(frame, mode):
    labels = frame["Label"].str.strip()
    benign = labels.str.upper() == "BENIGN"
    if mode == "binary":
        return labels.where(benign, "ATTACK").mask(benign, "BENIGN")
    return labels.mask(benign, "BENIGN")


def evaluate(train_path, test_path, *, mode="binary", seed=42):
    """Fit on the training capture and report metrics on a separate capture."""
    if mode not in {"binary", "multiclass"}:
        raise ValueError("Mode must be binary or multiclass")
    if Path(train_path).samefile(test_path):
        raise ValueError("Training and test must use separate CSV files")
    train, test = read_flows(train_path), read_flows(test_path)
    x_train = training_features(train)
    missing = [column for column in x_train if column not in test]
    if missing:
        raise ValueError(f"Test CSV is missing training features: {', '.join(missing)}")
    x_test = test[list(x_train)].apply(numeric_values)
    y_train, y_test = labels_for(train, mode), labels_for(test, mode)
    if y_train.nunique() < 2:
        raise ValueError(
            "The training CSV must contain at least two classes for the selected mode"
        )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, random_state=seed),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    labels = sorted(set(y_train) | set(y_test))
    return {
        "mode": mode,
        "seed": seed,
        "training_rows": len(train),
        "test_rows": len(test),
        "features": list(x_train),
        "labels": labels,
        "test_only_labels": sorted(set(y_test) - set(y_train)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=labels
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--mode", choices=("binary", "multiclass"), default="binary")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        report = evaluate(args.train, args.test, mode=args.mode, seed=args.seed)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
