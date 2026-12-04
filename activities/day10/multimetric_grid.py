"""Activity: GridSearchCV scored on precision, recall and f1, refit on recall;
then classification_report, confusion matrix and learning curve.

Run: uv run python activities/day10/multimetric_grid.py
     -> reports/day10/confusion_matrix.png, reports/day10/learning_curve.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import REPORTS, SEED, load_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, LearningCurveDisplay, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test, _ = load_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
grid = GridSearchCV(
    pipe,
    {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]},
    cv=cv,
    scoring={"precision": "precision", "recall": "recall", "f1": "f1"},
    refit="recall",  # missing a malignant tumour is the costly error
)
grid.fit(X_train, y_train)
i = grid.best_index_
r = grid.cv_results_
print(f"best params (by recall): {grid.best_params_}")
print(
    f"CV precision {r['mean_test_precision'][i]:.3f} | recall {r['mean_test_recall'][i]:.3f}"
    f" | f1 {r['mean_test_f1'][i]:.3f}"
)

pred = grid.predict(X_test)
print(classification_report(y_test, pred, target_names=["benign", "malignant"], digits=3))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["benign", "malignant"], cmap="Blues", ax=ax, colorbar=False
)
ax.set_title("Confusion matrix (test)")
fig.tight_layout()
fig.savefig(REPORTS / "confusion_matrix.png", dpi=120)

fig, ax = plt.subplots(figsize=(6, 4))
LearningCurveDisplay.from_estimator(
    grid.best_estimator_,
    X_train,
    y_train,
    cv=cv,
    scoring="recall",
    train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
    ax=ax,
    score_name="recall",
)
ax.set_title("Learning curve (recall, 5-fold CV)")
fig.tight_layout()
fig.savefig(REPORTS / "learning_curve.png", dpi=120)
print(f"saved confusion_matrix.png and learning_curve.png in {REPORTS}")
