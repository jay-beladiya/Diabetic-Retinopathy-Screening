"""Evaluate a trained model (or the two-model ensemble) on the held-out test
split and write outputs/results.json. The ensemble averages the grade
probabilities of EfficientNetB3 and ResNet50 — the architecture the project
has always described; this script is what makes its numbers real."""
import argparse
import json

import numpy as np
import tensorflow as tf
import yaml

from dataset import drop_duplicates, image_paths, load_labels, make_splits
from metrics import evaluate_grades


def predict(model_path: str, df, cfg) -> np.ndarray:
    model = tf.keras.models.load_model(model_path)
    size = cfg["model"]["image_size"]
    paths = image_paths(df, cfg["dataset"]["images_dir"], cfg["dataset"]["image_ext"])
    ds = tf.data.Dataset.from_tensor_slices(paths).map(
        lambda p: tf.cast(tf.image.resize(tf.image.decode_png(tf.io.read_file(p), channels=3),
                                          [size, size]), tf.float32) / 255.0
    ).batch(32)
    grade_proba, _ = model.predict(ds)
    return grade_proba


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", default=["outputs/efficientnetb3.keras"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = drop_duplicates(load_labels(cfg["dataset"]["labels_csv"],
                                     cfg["dataset"]["id_column"], cfg["dataset"]["label_column"]))
    _, _, test_df = make_splits(df, cfg["split"]["seed"],
                                cfg["split"]["val_fraction"], cfg["split"]["test_fraction"])
    proba = np.mean([predict(m, test_df, cfg) for m in args.models], axis=0)
    results = evaluate_grades(test_df["grade"].to_numpy(), proba.argmax(axis=1), proba)
    results["models"] = args.models
    results["test_rows"] = int(len(test_df))
    with open("outputs/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
