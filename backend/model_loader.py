import os
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "mobilenetv2_results",
    "mobilenetv2_final_model.keras"
)

model = None


def load_primary_model():
    global model

    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Primary model not found: {MODEL_PATH}"
            )

        model = tf.keras.models.load_model(MODEL_PATH)

        print("MobileNetV2 loaded successfully.")

    return model