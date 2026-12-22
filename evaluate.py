"""Reproduce the EICV7 comparison locally. Only aggregate scores are printed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = ["province", "ur", "member", "clust", "pov_jan"]
SEED = 42


def split(frame):
    if frame[COLUMNS].isna().any().any() or set(frame.pov_jan) != {0, 100}:
        raise ValueError("Expected complete EICV7 fields and a 0/100 poverty indicator")
    groups = frame.clust
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                       .split(frame, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    return train, test


def evaluate(frame):
    train, test = split(frame)
    # Explicit allowlist. No spending, poverty thresholds or IDs enter the models.
    encode = ColumnTransformer([
        ("location", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         ["province", "ur"]),
        ("size", StandardScaler(), ["member"]),
    ])
    x_train = encode.fit_transform(frame.iloc[train])
    x_test = encode.transform(frame.iloc[test])
    y = frame.pov_jan.eq(100).astype(int).to_numpy()
    models = {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(),
        "Balanced logistic regression": LogisticRegression(class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        "Neural network": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500,
                                        random_state=SEED),
    }
    print(f"Train: {len(train):,} | Test: {len(test):,} | Positive test labels: {y[test].sum():,}")
    print("| Model | Precision | Recall | Average precision | FP | FN |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, model in models.items():
        model.fit(x_train, y[train])
        scores = model.predict_proba(x_test)[:, 1]
        pred = scores >= .5
        actual = y[test]
        _, fp, fn, _ = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
        precision = precision_score(actual, pred, zero_division=0)
        recall = recall_score(actual, pred)
        ap = average_precision_score(actual, scores)
        print(f"| {name} | {precision:.1%} | {recall:.1%} | {ap:.1%} | {fp} | {fn} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to CS_EICV7_poverty_file.dta")
    args = parser.parse_args()
    evaluate(pd.read_stata(args.input, columns=COLUMNS, convert_categoricals=False))
