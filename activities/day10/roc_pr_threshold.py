"""Activity: ROC + precision-recall curves; pick the threshold that keeps recall >= 0.9.

The threshold is chosen with cross-validated probabilities on the TRAINING set, then checked
once on the test set (choosing it on the test set would leak).
Run: uv run python activities/day10/roc_pr_threshold.py  -> reports/day10/roc_pr.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import REPORTS, SEED, load_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test, _ = load_split()
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))

# 1) choose the threshold on out-of-fold training probabilities
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
ok = np.where(rec[:-1] >= 0.9)[0]  # thresholds that still give recall >= 0.9
best = ok[np.argmax(prec[ok])]  # among them, the one with the best precision
threshold = float(thr[best])
print(
    f"chosen threshold {threshold:.3f}"
    f" (train CV: recall {rec[best]:.3f}, precision {prec[best]:.3f})"
)

# 2) fit on all training data, evaluate once on test
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
print(
    f"test ROC AUC {roc_auc_score(y_test, proba):.3f}"
    f" | average precision {average_precision_score(y_test, proba):.3f}"
)
print(
    f"test @ {threshold:.3f}: recall {recall_score(y_test, pred):.3f},"
    f" precision {precision_score(y_test, pred):.3f}"
)
print(
    f"test @ 0.500: recall {recall_score(y_test, proba >= 0.5):.3f},"
    f" precision {precision_score(y_test, proba >= 0.5):.3f}"
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
RocCurveDisplay.from_predictions(y_test, proba, ax=axes[0], name="LogReg (C=0.1)")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set_title("ROC curve (test)")
PrecisionRecallDisplay.from_predictions(y_test, proba, ax=axes[1], name="LogReg (C=0.1)")
axes[1].axhline(precision_score(y_test, pred), color="grey", ls=":")
axes[1].axvline(recall_score(y_test, pred), color="grey", ls=":")
axes[1].set_title(f"Precision-recall (test), threshold {threshold:.2f}")
fig.tight_layout()
fig.savefig(REPORTS / "roc_pr.png", dpi=120)
print(f"saved {REPORTS / 'roc_pr.png'}")
