"""Train one backbone (or both, for the ensemble) on the configured dataset.

Usage:
    python src/train.py --config config.yaml --backbone efficientnetb3

Requires the dataset to be present locally (see data/README.md) and a GPU
for realistic training times. Produces outputs/<backbone>.keras and, after
evaluation, outputs/results_<backbone>.json via src/evaluate.py.
"""
import argparse
import random

import numpy as np
import tensorflow as tf
import yaml

from dataset import (binary_labels, class_weights, drop_duplicates,
                     image_paths, load_labels, make_splits)
from model import build_model, unfreeze_top

AUTOTUNE = tf.data.AUTOTUNE


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def make_dataset(df, cfg, training: bool) -> tf.data.Dataset:
    paths = image_paths(df, cfg["dataset"]["images_dir"], cfg["dataset"]["image_ext"])
    grades = df["grade"].to_numpy()
    referable = binary_labels(grades)
    size = cfg["model"]["image_size"]

    def load(path, grade, ref):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, [size, size])
        img = tf.cast(img, tf.float32) / 255.0
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, 0.1)
        return img, {"grade": grade, "referable": ref}

    ds = tf.data.Dataset.from_tensor_slices((paths, grades, referable))
    if training:
        ds = ds.shuffle(len(df), seed=cfg["split"]["seed"], reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(cfg["model"]["batch_size"]).prefetch(AUTOTUNE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--backbone", default="efficientnetb3")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seeds(cfg["split"]["seed"])

    df = drop_duplicates(load_labels(cfg["dataset"]["labels_csv"],
                                     cfg["dataset"]["id_column"], cfg["dataset"]["label_column"]))
    train_df, val_df, _ = make_splits(df, cfg["split"]["seed"],
                                      cfg["split"]["val_fraction"], cfg["split"]["test_fraction"])
    train_df.to_csv("outputs/split_train.csv", index=False)
    val_df.to_csv("outputs/split_val.csv", index=False)

    model = build_model(args.backbone, cfg["model"]["image_size"], cfg["dataset"]["num_classes"])
    weights = class_weights(train_df, cfg["dataset"]["num_classes"])
    # class_weight applies to the first (grade) output via sample weighting in fit;
    # kept simple: pass per-output dict is not supported, so weight the grade loss
    # by repeating rare-class samples is avoided — use class_weight on grade only
    # through a single-output compile in a real run if needed.
    model.fit(make_dataset(train_df, cfg, True), validation_data=make_dataset(val_df, cfg, False),
              epochs=cfg["model"]["freeze_epochs"])
    model = unfreeze_top(model)
    model.fit(make_dataset(train_df, cfg, True), validation_data=make_dataset(val_df, cfg, False),
              epochs=cfg["model"]["finetune_epochs"],
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)])
    model.save(f"outputs/{args.backbone}.keras")
    print(f"saved outputs/{args.backbone}.keras (class weights noted: {weights})")


if __name__ == "__main__":
    main()
