import os
import mysql.connector
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(BASE_DIR, ".env"))


def get_db_connection():
    try:
        db_config = {
            "host": os.getenv("MYSQL_HOST"),
            "port": int(os.getenv("MYSQL_PORT", 3306)),
            "user": os.getenv("MYSQL_USER"),
            "password": os.getenv("MYSQL_PASSWORD"),
            "database": os.getenv("MYSQL_DATABASE")
        }

        # Enable TLS verification when a CA certificate is provided
        ssl_ca = os.getenv("MYSQL_SSL_CA")

        if ssl_ca:
            db_config.update({
                "ssl_ca": ssl_ca,
                "ssl_verify_cert": True,
                "ssl_verify_identity": True
            })

        connection = mysql.connector.connect(**db_config)

        return connection

    except mysql.connector.Error as error:
        print("Database connection error:", error)
        raise


def save_prediction(
    prediction_id,
    image_path,
    gradcam_path,
    predicted_class,
    confidence,
    pneumonia_probability
):
    connection = get_db_connection()
    cursor = connection.cursor()

    query = """
        INSERT INTO predictions (
            prediction_id,
            image_path,
            gradcam_path,
            predicted_class,
            confidence,
            pneumonia_probability
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    values = (
        prediction_id,
        image_path,
        gradcam_path,
        predicted_class,
        confidence,
        pneumonia_probability
    )

    try:
        cursor.execute(query, values)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()

def save_feedback(prediction_id, is_correct, suggested_class=None):
    connection = get_db_connection()
    cursor = connection.cursor()

    query = """
        INSERT INTO feedback (
            prediction_id,
            is_correct,
            suggested_class
        )
        VALUES (%s, %s, %s)
    """

    try:
        cursor.execute(
            query,
            (prediction_id, is_correct, suggested_class)
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()



def save_model_predictions(prediction_id, predictions):
    connection = get_db_connection()
    cursor = connection.cursor()

    query = """
        INSERT INTO model_predictions (
            prediction_id,
            model_name,
            predicted_class,
            confidence,
            pneumonia_probability
        )
        VALUES (%s, %s, %s, %s, %s)
    """

    try:
        for model_name, result in predictions.items():
            values = (
                prediction_id,
                model_name,
                result["predicted_class"],
                result["confidence"],
                result["pneumonia_probability"]
            )

            cursor.execute(query, values)

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()

def get_prediction_image_path(prediction_id):
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    query = """
        SELECT image_path, gradcam_path
        FROM predictions
        WHERE prediction_id = %s
    """

    try:
        cursor.execute(query, (prediction_id,))
        result = cursor.fetchone()
        return result

    finally:
        cursor.close()
        connection.close()