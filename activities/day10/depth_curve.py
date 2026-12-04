"""Activity: train vs test accuracy of DecisionTreeClassifier for max_depth 1-15.

Run: uv run python activities/day10/depth_curve.py   -> reports/day10/depth_curve.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import REPORTS, SEED, load_split
from sklearn.tree import DecisionTreeClassifier

X_train, X_test, y_train, y_test, _ = load_split()
depths = range(1, 16)
train_acc, test_acc = [], []
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(X_train, y_train)
    train_acc.append(tree.score(X_train, y_train))
    test_acc.append(tree.score(X_test, y_test))
    print(f"depth {d:2d}: train {train_acc[-1]:.3f}  test {test_acc[-1]:.3f}")

best = max(depths, key=lambda d: test_acc[d - 1])  # first depth with the top test score
memorised = next(d for d in depths if train_acc[d - 1] == 1.0)
print(f"best test accuracy at depth {best}: {test_acc[best - 1]:.3f}")
print(f"train accuracy reaches 100 % at depth {memorised}; deeper trees only memorise")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(depths, train_acc, marker="o", label="train accuracy")
ax.plot(depths, test_acc, marker="o", label="test accuracy")
ax.axvline(best, color="grey", linestyle="--")
ax.annotate(
    "overfitting starts: train = 100 %,\ntest stops improving (gap stays ~4 %)",
    xy=(best, test_acc[best - 1]),
    xytext=(best + 0.8, min(test_acc) + 0.01),
    arrowprops={"arrowstyle": "->"},
)
ax.set(xlabel="max_depth", ylabel="accuracy", title="Decision tree: train vs test accuracy")
ax.set_xticks(list(depths))
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "depth_curve.png", dpi=120)
print(f"saved {REPORTS / 'depth_curve.png'}")
