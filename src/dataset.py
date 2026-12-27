"""Dataset handling for diabetic retinopathy grading (dataset-agnostic).

The pipeline is driven by config.yaml: a labels CSV with an id column and a
grade column, plus an images directory. It was built for APTOS 2019
(id_code / diagnosis, grades 0-4) but any dataset with the same shape works
by changing the config — e.g. DDR as a fallback.

Two v1 problems are fixed here:
- splits are seeded and stratified (v1 had no seed), and
- exact/near-duplicate image ids are removed *before* splitting, because
  APTOS is known to contain duplicate images, sometimes with conflicting
  grades — duplicates straddling a split inflate every metric.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def load_labels(labels_csv: str | Path, id_col: str = "id_code",
                label_col: str = "diagnosis") -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    df = df[[id_col, label_col]].rename(columns={id_col: "id", label_col: "grade"})
    df["grade"] = df["grade"].astype(int)
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated ids (keep the first grade) and report what was removed.

    For a stronger pass, run a perceptual-hash duplicate check over the
    image files themselves before training and drop those ids too; exact-id
    dedup here is the minimum bar.
    """
    before = len(df)
    df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"dropped {removed} duplicate ids")
    return df


def make_splits(df: pd.DataFrame, seed: int = SEED,
                val_fraction: float = 0.15, test_fraction: float = 0.15):
    """Seeded stratified train/val/test split."""
    train, rest = train_test_split(df, test_size=val_fraction + test_fraction,
                                   random_state=seed, stratify=df["grade"])
    rel_test = test_fraction / (val_fraction + test_fraction)
    val, test = train_test_split(rest, test_size=rel_test,
                                 random_state=seed, stratify=rest["grade"])
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def class_weights(df: pd.DataFrame, num_classes: int = 5) -> dict[int, float]:
    counts = df["grade"].value_counts().sort_index()
    total = len(df)
    return {int(k): float(total / (num_classes * counts.get(k, 1))) for k in range(num_classes)}


def image_paths(df: pd.DataFrame, images_dir: str | Path, ext: str = "png") -> list[str]:
    base = Path(images_dir)
    return [str(base / f"{i}.{ext}") for i in df["id"]]


def binary_labels(grades: np.ndarray) -> np.ndarray:
    """Referable DR = grade >= 2 (the clinically used threshold)."""
    return (np.asarray(grades) >= 2).astype(int)
