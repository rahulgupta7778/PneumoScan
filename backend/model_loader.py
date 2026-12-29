import os
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATHS = {
    "mobilenetv2": os.path.join(
        BASE_DIR,
        "mobilenetv2_results",
        "mobilenetv2_final_model.keras"
    ),
    "baseline_cnn": os.path.join(
        BASE_DIR,
        "baseline_cnn_results",
        "baseline_cnn_final.keras"
    ),
    "resnet50": os.path.join(
        BASE_DIR,
        "resnet50_results",
        "resnet50_final_model.keras"
    )
}

models = {}

def load_model_by_name(model_name):
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_name}")

    if model_name not in models:
        model_path = MODEL_PATHS[model_name]

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[model_name] = tf.keras.models.load_model(model_path)

        print(f"{model_name} loaded successfully.")

    return models[model_name]


def load_primary_model():
    return load_model_by_name("mobilenetv2")