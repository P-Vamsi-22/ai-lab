"""Shared data for the Day 10 activities: breast cancer dataset, one fixed stratified split.

The positive class (1) is MALIGNANT, the rarer and more important class (212 of 569 = 37 %),
so recall means "how many cancers did we catch".
"""

from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 42
REPORTS = Path(__file__).resolve().parents[2] / "reports" / "day10"
REPORTS.mkdir(parents=True, exist_ok=True)


def load_split():
    data = load_breast_cancer()
    X, y = data.data, 1 - data.target  # sklearn: 0 = malignant -> flip so 1 = malignant
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    return X_train, X_test, y_train, y_test, list(data.feature_names)
