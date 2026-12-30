import tensorflow as tf
from backend.model_loader import load_primary_model
from gradcam_utils import generate_gradcam_visualization


IMG_SIZE = 224


def preprocess_image(image_bytes):
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    return tf.expand_dims(image, axis=0)


def predict_image(image_bytes):
    model = load_primary_model()

    img_array = preprocess_image(image_bytes)

    probability = float(
        model.predict(img_array, verbose=0)[0][0]
    )

    predicted_class = (
        "PNEUMONIA" if probability >= 0.5 else "NORMAL"
    )

    confidence = (
        probability if predicted_class == "PNEUMONIA"
        else 1 - probability
    )

    gradcam_result = generate_gradcam_visualization(
        img_array,
        model,
        predicted_class
    )

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence * 100, 2),
        "pneumonia_probability": round(probability * 100, 2),
        "image_array": img_array,
        "gradcam": gradcam_result
    }