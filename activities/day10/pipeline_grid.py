"""Activity: Pipeline(StandardScaler, LogisticRegression) + GridSearchCV over C.

The scaler is a pipeline step, so inside every CV fold it is fitted on that fold's training part
only, and the test set is used once at the very end - no preprocessing ever sees test data.
Run: uv run python activities/day10/pipeline_grid.py
"""

from common import SEED, load_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test, _ = load_split()
print(f"train {len(y_train)} rows ({y_train.mean():.0%} malignant) | test {len(y_test)} rows")

pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
grid = GridSearchCV(
    pipe,
    {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    scoring="accuracy",
)
grid.fit(X_train, y_train)  # only training data goes in

for c, mean, std in zip(
    grid.cv_results_["param_clf__C"],
    grid.cv_results_["mean_test_score"],
    grid.cv_results_["std_test_score"],
    strict=True,
):
    print(f"  C={c:<7} CV accuracy {mean:.3f} ± {std:.3f}")
print(f"best C = {grid.best_params_['clf__C']} | best CV accuracy = {grid.best_score_:.3f}")
print(f"test accuracy (used once, at the end) = {grid.score(X_test, y_test):.3f}")
