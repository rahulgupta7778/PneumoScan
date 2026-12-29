import numpy as np
import tensorflow as tf
import cv2


def make_gradcam_heatmap(img_array, model, class_index=1):
    base_model = model.get_layer("mobilenetv2_1.00_224")
    last_conv_layer = base_model.get_layer("out_relu")

    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        x = model.get_layer("rescaling_2")(img_array)
        x = model.get_layer("data_augmentation")(x, training=False)
        x = model.get_layer("rescaling_3")(x)

        conv_outputs, base_outputs = feature_model(x, training=False)

        x = model.get_layer("global_average_pooling2d_1")(base_outputs)
        x = model.get_layer("dropout_1")(x, training=False)
        predictions = model.get_layer("dense_1")(x)

        target_score = (
            predictions[:, 0]
            if class_index == 1
            else 1 - predictions[:, 0]
        )

    gradients = tape.gradient(target_score, conv_outputs)

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


def generate_gradcam_visualization(img_array, model, predicted_class):
    class_index = 1 if predicted_class == "PNEUMONIA" else 0

    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        class_index
    )

    heatmap_resized = cv2.resize(heatmap, (224, 224))

    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_colored = cv2.cvtColor(
        heatmap_colored,
        cv2.COLOR_BGR2RGB
    )

    original = np.uint8(
        np.clip(img_array[0].numpy(), 0, 255)
    )

    overlay = cv2.addWeighted(
        original, 0.6,
        heatmap_colored, 0.4,
        0
    )

    return {
        "heatmap": heatmap_resized,
        "overlay": overlay
    }