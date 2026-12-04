"""Day 10 lab: ticket priority baseline."""

import joblib

from ai_lab.priority import train
from ai_lab.priority.data import PRIORITIES, make_tickets


def test_dataset_is_seeded_and_imbalanced():
    a, b = make_tickets(seed=1), make_tickets(seed=1)
    assert a.equals(b)  # same seed -> same tickets
    counts = a["priority"].value_counts(normalize=True)
    assert set(counts.index) == set(PRIORITIES)
    assert counts["critical"] < counts["medium"]  # critical is the rare class


def test_tfidf_is_inside_the_pipeline():
    # The vectorizer must be a pipeline step: then CV and the train/test split refit it on
    # training text only, so no test words leak into the vocabulary.
    steps = [name for name, _ in train.build_pipeline().steps]
    assert steps == ["tfidf", "clf"]


def test_training_is_reproducible_and_saves_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = train.main()
    second = train.main()
    assert first["test_macro_f1"] == second["test_macro_f1"]
    assert first["test_macro_f1"] > 0.6  # baseline is clearly better than chance (0.25)
    assert (tmp_path / "reports/priority/misclassified_20.csv").exists()
    model = joblib.load(tmp_path / "models/priority_baseline.joblib")
    assert model.predict(["The VPN is down for everyone."])[0] == "critical"
    assert model.predict(["Please create a new account for the CRM."])[0] == "low"
