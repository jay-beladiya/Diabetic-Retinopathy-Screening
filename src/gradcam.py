"""Grad-CAM overlays for a trained model.

For README figures use IDRiD images (CC BY 4.0, attribution in the README),
never APTOS images — the APTOS competition rules do not allow
redistribution. Optionally, IDRiD's lesion masks for 81 images let you check
whether the heatmap actually lands on annotated lesions instead of treating
Grad-CAM as decoration.
"""
import numpy as np
import tensorflow as tf


def gradcam_heatmap(model: tf.keras.Model, image: np.ndarray,
                    target_class: int) -> np.ndarray:
    """Standard Grad-CAM against the backbone's last convolutional output.

    Rebuilds a small graph: image -> backbone -> (last conv output, grade
    logits), where the grade logits are recomputed from the conv output by
    global-average-pooling and the model's own dense head.
    """
    backbone = model.layers[1]
    last_conv = None
    for layer in reversed(backbone.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
            break
    if last_conv is None:
        raise ValueError("no Conv2D layer found in backbone")
    grade_head = model.get_layer("grade")

    x = tf.expand_dims(tf.cast(image, tf.float32), 0)
    with tf.GradientTape() as tape:
        conv_out = backbone(x, training=False)  # final feature map of the backbone
        tape.watch(conv_out)
        pooled = tf.reduce_mean(conv_out, axis=[1, 2])
        logits = grade_head(pooled)
        score = logits[:, target_class]
    grads = tape.gradient(score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=[0, 1, 2])
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()
