import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import binary_labels, class_weights, drop_duplicates, load_labels, make_splits  # noqa: E402
from metrics import evaluate_grades  # noqa: E402

LABELS = Path(__file__).resolve().parents[1] / "data" / "labels_example.csv"


def test_splits_are_stratified_seeded_and_disjoint():
    df = drop_duplicates(load_labels(LABELS))
    train, val, test = make_splits(df, seed=42)
    assert len(train) + len(val) + len(test) == len(df)
    assert not (set(train.id) & set(val.id) or set(train.id) & set(test.id) or set(val.id) & set(test.id))
    train2, val2, test2 = make_splits(df, seed=42)
    assert list(train.id) == list(train2.id) and list(test.id) == list(test2.id)
    # stratification: each split's grade share stays close to the overall share
    overall = df["grade"].value_counts(normalize=True).sort_index()
    for split in (train, val, test):
        share = split["grade"].value_counts(normalize=True).sort_index()
        assert np.allclose(share.reindex(overall.index, fill_value=0), overall, atol=0.05)


def test_class_weights_favour_rare_classes():
    df = load_labels(LABELS)
    w = class_weights(df)
    counts = df["grade"].value_counts()
    rarest = int(counts.idxmin())
    commonest = int(counts.idxmax())
    assert w[rarest] > w[commonest]


def test_binary_labels_threshold():
    assert binary_labels(np.array([0, 1, 2, 3, 4])).tolist() == [0, 0, 1, 1, 1]


def test_metrics_perfect_prediction():
    y = np.array([0, 1, 2, 3, 4, 2, 0])
    proba = np.eye(5)[y]
    out = evaluate_grades(y, y, proba)
    assert out["qwk"] == 1.0 and out["accuracy"] == 1.0
    assert out["referable_dr_auc"] == 1.0
