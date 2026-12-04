"""Train and evaluate the ticket priority baseline, then save the model and a model card.

Run:  uv run python -m ai_lab.priority.train
Order matters for honest numbers: split first, then fit TF-IDF + model on the training part only
(it is one Pipeline, so cross-validation refits the vectorizer inside every fold).
"""

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from ai_lab.priority.data import PRIORITIES, make_tickets

SEED = 42
DATA = Path("data/tickets.csv")
MODEL = Path("models/priority_baseline.joblib")
REPORTS = Path("reports/priority")


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(
                    C=5.0, class_weight="balanced", max_iter=2000, random_state=SEED
                ),
            ),
        ]
    )


def main() -> dict:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        make_tickets(seed=SEED).to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["priority"], test_size=0.25, stratify=df["priority"], random_state=SEED
    )
    pipe = build_pipeline()

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    print(f"5-fold CV macro F1 (train only): {cv_f1.mean():.3f} ± {cv_f1.std():.3f}")

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    report = classification_report(y_test, pred, labels=PRIORITIES, digits=3, output_dict=True)
    print(classification_report(y_test, pred, labels=PRIORITIES, digits=3))
    cm = confusion_matrix(y_test, pred, labels=PRIORITIES)
    print("confusion matrix (rows = true, cols = predicted):", PRIORITIES)
    print(cm)

    # error analysis: the first 20 misclassified test tickets, with the model's confidence
    REPORTS.mkdir(parents=True, exist_ok=True)
    proba = pipe.predict_proba(X_test).max(axis=1)
    errors = pd.DataFrame(
        {"text": X_test, "true": y_test, "predicted": pred, "confidence": np.round(proba, 2)}
    )
    errors = errors[errors["true"] != errors["predicted"]]
    errors.head(20).to_csv(REPORTS / "misclassified_20.csv", index_label="row")
    print(
        f"\n{len(errors)} misclassified of {len(y_test)};"
        f" first 20 -> {REPORTS / 'misclassified_20.csv'}"
    )
    print(errors.groupby(["true", "predicted"]).size().sort_values(ascending=False).to_string())

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL)
    metrics = {
        "date": date.today().isoformat(),
        "seed": SEED,
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_macro_f1_mean": round(float(cv_f1.mean()), 3),
        "cv_macro_f1_std": round(float(cv_f1.std()), 3),
        "test_macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
        "test_accuracy": round(float(report["accuracy"]), 3),
        "per_class": {
            p: {
                k: round(float(report[p][k]), 3)
                for k in ("precision", "recall", "f1-score", "support")
            }
            for p in PRIORITIES
        },
        "confusion_matrix": {"labels": PRIORITIES, "matrix": cm.tolist()},
        "misclassified": int(len(errors)),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {MODEL} and {REPORTS / 'metrics.json'}")
    return metrics


if __name__ == "__main__":
    main()
