"""Keras 3 model definitions: EfficientNetB3 and ResNet50 backbones with a
5-class grading head and a binary referable-DR head.

v1 used APIs that no longer exist (`keras.preprocessing.image.ImageDataGenerator`,
`evaluate_generator`, `Adam(lr=...)`, saving to a `.model` path). Everything
here is current Keras 3.
"""
import keras
from keras import layers

BACKBONES = {
    "efficientnetb3": keras.applications.EfficientNetB3,
    "resnet50": keras.applications.ResNet50,
}


def build_model(backbone: str = "efficientnetb3", image_size: int = 384,
                num_classes: int = 5) -> keras.Model:
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}, choose from {sorted(BACKBONES)}")
    base = BACKBONES[backbone](include_top=False, weights="imagenet",
                               input_shape=(image_size, image_size, 3))
    base.trainable = False  # phase 1: train heads only; train.py unfreezes later
    inputs = keras.Input(shape=(image_size, image_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    grade = layers.Dense(num_classes, activation="softmax", name="grade")(x)
    referable = layers.Dense(1, activation="sigmoid", name="referable")(x)
    model = keras.Model(inputs, [grade, referable], name=f"{backbone}_dr")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4),
        loss={"grade": "sparse_categorical_crossentropy",
              "referable": "binary_crossentropy"},
        loss_weights={"grade": 1.0, "referable": 0.5},
        metrics={"grade": "accuracy"},
    )
    return model


def unfreeze_top(model: keras.Model, backbone_layers: int = 30) -> keras.Model:
    """Phase 2: unfreeze the top block of the backbone for fine-tuning."""
    base = model.layers[1]
    base.trainable = True
    for layer in base.layers[:-backbone_layers]:
        layer.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss={"grade": "sparse_categorical_crossentropy",
              "referable": "binary_crossentropy"},
        loss_weights={"grade": 1.0, "referable": 0.5},
        metrics={"grade": "accuracy"},
    )
    return model
