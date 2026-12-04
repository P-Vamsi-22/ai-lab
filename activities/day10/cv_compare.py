"""Activity: cross_val_score (cv=5) - LogisticRegression vs RandomForestClassifier.

Run: uv run python activities/day10/cv_compare.py
"""

from common import SEED, load_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_train, _, y_train, _, _ = load_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {
    "LogisticRegression (scaled)": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000)
    ),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=300, random_state=SEED),
}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(
        f"{name:<28} folds {[round(float(s), 3) for s in scores]}"
        f"  mean {scores.mean():.3f}  std {scores.std():.3f}"
    )
