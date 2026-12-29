# PneumoScan — Project Documentation

> **Purpose of this document:** This is the learning and revision guide for the PneumoScan project. It explains what was built, why each part exists, how the complete system works, and how the machine-learning models are used by the application. It is intentionally written in straightforward technical English so that the project can be understood again after a break.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [What the Application Does](#2-what-the-application-does)
3. [Problem Statement and Objective](#3-problem-statement-and-objective)
4. [Technology Stack](#4-technology-stack)
5. [Dataset](#5-dataset)
6. [Understanding the Dataset Split](#6-understanding-the-dataset-split)
7. [Data Preparation and Preprocessing](#7-data-preparation-and-preprocessing)
8. [Exploratory Data Analysis](#8-exploratory-data-analysis)
9. [Model Development](#9-model-development)
10. [Model Evaluation and Selection](#10-model-evaluation-and-selection)
11. [Understanding Grad-CAM](#11-understanding-grad-cam)
12. [Application Architecture](#12-application-architecture)
13. [Backend: FastAPI](#13-backend-fastapi)
14. [How Image Prediction Works](#14-how-image-prediction-works)
15. [Model Loading](#15-model-loading)
16. [Frontend](#16-frontend)
17. [MySQL Database](#17-mysql-database)
18. [Feedback and Secondary Model Workflow](#18-feedback-and-secondary-model-workflow)
19. [Complete Application Workflow](#19-complete-application-workflow)
20. [Project Directory Structure](#20-project-directory-structure)
21. [Environment Setup and Running the Project](#21-environment-setup-and-running-the-project)
22. [Important Concepts to Revise](#22-important-concepts-to-revise)
23. [Testing Performed](#23-testing-performed)
24. [Limitations and Responsible Use](#24-limitations-and-responsible-use)
25. [Possible Future Improvements](#25-possible-future-improvements)
26. [Quick Revision Summary](#26-quick-revision-summary)

---

# 1. Project Overview

**PneumoScan — AI-Assisted Chest X-ray Analysis** is an image-classification project that uses deep learning to classify chest X-ray images into two categories:

- **NORMAL**
- **PNEUMONIA**

The project was developed as an end-to-end machine-learning application. It does not stop after training a model in a notebook. The trained models are connected to a backend API, a web interface, an image-explanation method called Grad-CAM, and a MySQL database.

The main idea is to let a user upload a chest X-ray image and receive a model-generated classification. The application also displays a Grad-CAM visualization to provide a visual indication of image regions that influenced the primary model's output.

Three models were trained and evaluated:

1. Baseline CNN
2. MobileNetV2
3. ResNet50

MobileNetV2 was selected as the primary model because it achieved a strong balance of test performance in the experiments. The other two models are used as secondary models in the feedback workflow.

**Important:** This is an educational and research prototype. It is not a medical device and must not be used to diagnose, rule out, or treat pneumonia.

# 2. What the Application Does

The application supports the following workflow:

1. A user opens the PneumoScan web interface.
2. The user uploads a chest X-ray image in JPEG or PNG format.
3. The FastAPI backend receives and validates the upload.
4. The image is preprocessed to the input format expected by the model.
5. MobileNetV2 produces the primary prediction.
6. The application calculates the predicted class, confidence and pneumonia probability.
7. Grad-CAM generates a heatmap and overlay for visual interpretation.
8. The uploaded image, Grad-CAM output and prediction information are saved.
9. The prediction is recorded in MySQL.
10. The user can indicate whether the prediction appears correct.
11. If the user reports that the prediction is incorrect and provides a suggested class, the Baseline CNN and ResNet50 are also run.
12. The secondary model outputs are saved and returned to the interface.

The user's suggested class is feedback, not verified medical ground truth. Agreement between models also does not prove that a prediction is medically correct.

# 3. Problem Statement and Objective

## Problem

Chest X-rays are commonly used by healthcare professionals when examining respiratory conditions. Interpreting medical images requires domain knowledge and professional judgement.

The machine-learning task in this project is a **binary image-classification problem**: given a chest X-ray image, predict whether the image belongs to the NORMAL or PNEUMONIA class represented in the training dataset.

## Objective

The project aims to:

- Prepare and examine a public chest X-ray dataset.
- Train multiple deep-learning models for binary image classification.
- Compare their performance using appropriate evaluation metrics.
- Select a primary model based on experimental results.
- make the trained model available through an API.
- Build a web interface for image submission and result display.
- Generate Grad-CAM visualizations for the primary model.
- Store prediction records and user feedback in MySQL.
- Demonstrate a complete machine-learning application workflow.

# 4. Technology Stack

| Technology | Role in the project |
|---|---|
| Python 3.10.11 | Main programming language |
| TensorFlow 2.10.0 / Keras | Building, training and loading deep-learning models |
| FastAPI | Backend API |
| Uvicorn | ASGI server used to run FastAPI |
| HTML | Frontend page structure |
| CSS | Frontend styling and responsive layout |
| JavaScript | Frontend interactions and API communication |
| MySQL | Storing prediction, feedback and secondary-model records |
| mysql-connector-python | Connecting Python code to MySQL |
| OpenCV | Image handling and saving Grad-CAM output |
| NumPy | Numerical operations |
| Pandas | Working with experiment and evaluation data |
| python-dotenv | Loading database configuration from `.env` |
| Jupyter Notebook | Experimentation, training and evaluation |
| VS Code | Local development environment |

The project uses a local Python virtual environment named `.venv_tf210`. A virtual environment keeps the project's Python packages separate from other Python installations.

# 5. Dataset

The project uses the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:

- Dataset identifier: `paultimothymooney/chest-xray-pneumonia`
- Classes: `NORMAL` and `PNEUMONIA`
- Image type: chest X-ray images

The original dataset contains:

| Class | Number of images |
|---|---:|
| NORMAL | 1,583 |
| PNEUMONIA | 4,273 |
| **Total** | **5,856** |

After the duplicate-removal stage used in this project, the dataset contained:

| Class | Number of images |
|---|---:|
| NORMAL | 1,579 |
| PNEUMONIA | 4,245 |
| **Total** | **5,824** |

The dataset is imbalanced: it contains considerably more PNEUMONIA images than NORMAL images. This matters because accuracy alone can hide poor performance on the smaller class.

## Why use this dataset?

It is a publicly available image dataset suitable for learning image classification and comparing convolutional neural-network approaches. It is not a substitute for a carefully curated clinical dataset.

# 6. Understanding the Dataset Split

The cleaned dataset was divided into three subsets:

- **Training set:** used to update model weights.
- **Validation set:** used during model development to monitor performance and guide model selection.
- **Test set:** held aside for final evaluation.

The project used an image-level stratified split.

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,263 | 3,396 | 4,659 |
| Validation | 158 | 424 | 582 |
| Test | 158 | 425 | 583 |
| **Total** | **1,579** | **4,245** | **5,824** |

## What does stratified splitting mean?

A stratified split tries to preserve the class proportions in each subset. This is useful when one class has many more examples than another.

## Why separate the test set?

If the test set is repeatedly used to make training decisions, it stops being a genuinely independent final check. The validation set is used during development, while the test set is reserved for the final comparison.

## Important dataset limitation: patient-level leakage

The available dataset does not provide complete patient identifiers for all images. The split was performed at image level, not at patient level. Therefore, it cannot be guaranteed that images from the same patient are separated across training, validation and test sets.

If related images from one patient appear in more than one split, the evaluation may be more optimistic than evaluation on entirely unseen patients. This limitation should be stated when presenting the results.

# 7. Data Preparation and Preprocessing

Preprocessing converts the original image files into a consistent format that can be passed to a neural network.

The project preparation process included:

1. Organizing images into the two class folders.
2. Checking the image collection and class counts.
3. Removing duplicate images identified during dataset cleaning.
4. Creating training, validation and test manifests.
5. Splitting the dataset using stratification.
6. Resizing images to the dimensions required by the model pipelines.
7. Applying the input scaling or preprocessing required by each model.
8. Saving the split information so that the experiments can use consistent data partitions.

## Why resize images?

Neural networks generally expect a consistent input height and width. A consistent image size also makes it possible to process images in batches.

The application inference pipeline uses **224 × 224** RGB images.

## Why use model-specific preprocessing?

Different models may have been trained with different input ranges or preprocessing operations. The application must use the same preprocessing expected during training. Otherwise, the model receives inputs that differ from the data it learned from, which can affect predictions.

In the current inference code:

- The image is decoded into three channels.
- `resize_with_pad` resizes it to 224 × 224 while preserving the image's aspect ratio through padding.
- The result is converted to `float32`.
- MobileNetV2 receives this tensor without dividing it by 255 in the application code.
- The Baseline CNN secondary inference input is divided by 255.
- ResNet50 receives the unscaled tensor.

Do not casually change these operations. They should remain consistent with the corresponding model-training pipelines.

## Why save manifests?

A manifest records which image belongs to which split and class. It helps make experiments repeatable and prevents each notebook from independently creating a different split.

The project contains:

- `manifests/chest_xray_manifest.csv`
- `manifests/train_manifest.csv`
- `manifests/val_manifest.csv`
- `manifests/test_manifest.csv`

# 8. Exploratory Data Analysis

Exploratory Data Analysis (EDA) is the process of examining data before model training.

For this image dataset, useful checks include:

- Number of images in each class.
- Class imbalance.
- Image dimensions and image formats.
- Duplicate images.
- Sample images from both classes.
- Whether images can be opened and decoded correctly.
- The distribution of images across the training, validation and test splits.

EDA is important because a model can only learn reliably when the input data is understood and prepared properly.

For this project, the EDA and Baseline CNN work is recorded in:

`Notebooks/EDA & baseline_cnn.ipynb`

# 9. Model Development

Three deep-learning models were trained and compared.

## 9.1 Convolutional Neural Network (Baseline CNN)

A Convolutional Neural Network (CNN) is designed to learn patterns from images.

A CNN commonly uses:

- **Convolution layers:** learn visual features such as edges, textures and shapes.
- **Activation functions:** introduce non-linearity so the network can learn more complex patterns.
- **Pooling layers:** reduce the spatial size of feature maps.
- **Dense layers:** use extracted features to make a classification.
- **Output layer:** produces the final class probability.

The Baseline CNN acts as the project's custom CNN reference model. It provides a result against which transfer-learning models can be compared.

Saved final model:

`baseline_cnn_results/baseline_cnn_final.keras`

## 9.2 MobileNetV2

MobileNetV2 is a convolutional neural-network architecture designed to be computationally efficient.

It uses depthwise separable convolutions and inverted residual blocks to reduce computation while learning useful image features.

The project uses MobileNetV2 as the primary model.

Why it was selected:

- It achieved strong test performance in the experiments.
- It provides a useful balance of classification performance and model efficiency.
- It can be loaded by the application for the main prediction workflow.

Saved final model:

`mobilenetv2_results/mobilenetv2_final_model.keras`

## 9.3 ResNet50

ResNet50 is a 50-layer residual network. Its residual connections help information and gradients flow through a deep network.

A residual connection provides a shortcut path around some layers. This helps make deeper networks easier to train.

ResNet50 was trained as another model for comparison. In the application, it is used as a secondary model when the user reports that the primary prediction is incorrect.

Saved final model:

`resnet50_results/resnet50_final_model.keras`

## 9.4 Why train more than one model?

Training multiple models allows the project to compare different approaches rather than assuming one architecture will perform best.

The comparison helps answer:

- Which model performs best on the held-out test set?
- Which model detects the PNEUMONIA class more consistently?
- Which model produces fewer false positives and false negatives?
- Is a more complex architecture necessarily better for this dataset?
- Which model is most suitable for the primary application workflow?

# 10. Model Evaluation and Selection

A classification model should be evaluated using more than accuracy.

The final test results recorded for this project are:

| Metric | Baseline CNN | MobileNetV2 | ResNet50 |
|---|---:|---:|---:|
| Accuracy | 93.48% | **95.37%** | 93.48% |
| Precision | 93.48% | 96.28% | **97.54%** |
| Recall | 97.88% | **97.41%** | 93.41% |
| F1-score | 95.63% | **96.84%** | 95.43% |
| ROC-AUC | 97.52% | 98.66% | **98.71%** |

MobileNetV2 was selected as the primary model. It achieved the highest accuracy and F1-score among these three test results, with high recall and ROC-AUC as well.

ResNet50 achieved the highest precision and ROC-AUC, while the Baseline CNN also achieved high recall. Model selection depends on the complete evaluation and the project's intended use, not on one metric alone.

## 10.1 Accuracy

Accuracy is the fraction of all predictions that are correct.

`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

Accuracy is easy to understand, but it may be misleading when the dataset is imbalanced.

## 10.2 Precision

Precision answers:

> Of all images predicted as PNEUMONIA, how many actually belonged to the PNEUMONIA class in the test labels?

`Precision = TP / (TP + FP)`

Higher precision means fewer false-positive predictions.

## 10.3 Recall

Recall answers:

> Of all test images labelled PNEUMONIA, how many did the model correctly identify?

`Recall = TP / (TP + FN)`

Recall is important when examining how many positive examples the model misses.

## 10.4 F1-score

F1-score is the harmonic mean of precision and recall.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

It is useful when both false positives and false negatives matter.

## 10.5 ROC-AUC

The ROC curve plots the true-positive rate against the false-positive rate at different classification thresholds.

ROC-AUC summarizes how well the model separates the two classes across thresholds. A higher value indicates better separation on the evaluated data, but it does not prove clinical reliability.

## 10.6 Confusion matrices

A confusion matrix compares actual labels with predicted labels.

For this project, the class order is:

1. NORMAL
2. PNEUMONIA

The test confusion matrices are:

**Baseline CNN**

| Actual \ Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 129 | 29 |
| PNEUMONIA | 9 | 416 |

**MobileNetV2**

| Actual \ Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 142 | 16 |
| PNEUMONIA | 11 | 414 |

**ResNet50**

| Actual \ Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 148 | 10 |
| PNEUMONIA | 28 | 397 |

The terms mean:

- **True Negative (TN):** a NORMAL image correctly predicted as NORMAL.
- **False Positive (FP):** a NORMAL image predicted as PNEUMONIA.
- **False Negative (FN):** a PNEUMONIA image predicted as NORMAL.
- **True Positive (TP):** a PNEUMONIA image correctly predicted as PNEUMONIA.

For the MobileNetV2 matrix, for example, 414 PNEUMONIA test images were correctly predicted as PNEUMONIA, while 11 were predicted as NORMAL.

## 10.7 Where are the evaluation outputs saved?

The model result folders contain saved models, histories, logs, metrics, reports, prediction files and plots.

Examples:

- `mobilenetv2_results/mobilenetv2_final_test_metrics.json`
- `mobilenetv2_results/mobilenetv2_final_test_report.txt`
- `mobilenetv2_results/mobilenetv2_final_test_confusion_matrix.png`
- `baseline_cnn_results/evaluation_metrics.json`
- `baseline_cnn_results/confusion_matrix.png`
- `resnet50_results/resnet50_final_test_metrics.json`
- `resnet50_results/resnet50_test_confusion_matrix.csv`
- `final_model_comparison.csv`
- `final_model_selection.json`

The final evaluation notebook is:

`Notebooks/Final_Model_Evaluation.ipynb`

# 11. Understanding Grad-CAM

Grad-CAM stands for **Gradient-weighted Class Activation Mapping**.

It is a visual explanation technique used with convolutional neural networks. It creates a heatmap that highlights image regions that contributed to a model's output for a selected class.

In simple terms:

- The model makes a prediction.
- Grad-CAM examines gradients related to the target class.
- These gradients are used to calculate the importance of feature-map channels.
- The weighted feature maps are combined into a heatmap.
- The heatmap is resized and placed over the original image to create an overlay.

## Why is Grad-CAM included?

A prediction such as `PNEUMONIA` gives the user a class label, but it does not show which image regions influenced the model. Grad-CAM provides a visual aid for inspecting the model's behaviour.

## Grad-CAM in this project

- Grad-CAM is generated for the primary MobileNetV2 model.
- The target convolutional layer recorded for the implementation is `out_relu`.
- The final feature-map heatmap is 7 × 7 before it is resized for display.
- The application saves the overlay and returns its URL to the frontend.

Important: Grad-CAM is not a medical segmentation, proof of disease location, or proof that the model reasoned correctly. A highlighted region should not be interpreted as a clinically confirmed finding.

Relevant files:

- `gradcam_utils.py`
- `Notebooks/GradCAM_Visualization.ipynb`
- `gradcam_results/`

# 12. Application Architecture

The application is divided into three main parts:

## Frontend

The frontend is the web page the user interacts with. It allows the user to upload an image, view the prediction and Grad-CAM output, and submit feedback.

## Backend

The backend receives requests from the frontend. It validates the image, calls the prediction functions, saves image files, communicates with MySQL and returns JSON responses.

## Database and file storage

MySQL stores structured information such as prediction details and feedback. The uploaded image and Grad-CAM image are stored as files in the backend storage directories. Their paths are recorded in the database rather than storing the image bytes directly in database columns.

Simplified architecture:

```text
                 USER
                  |
                  v
          FRONTEND (HTML/CSS/JS)
                  |
             HTTP requests
                  |
                  v
            FASTAPI BACKEND
             /           \
            /             \
           v               v
    IMAGE PROCESSING     MYSQL DATABASE
           |
           v
     MOBILENETV2 MODEL
           |
       Prediction
           |
           v
        GRAD-CAM
           |
           v
    Result returned to frontend

 If feedback says prediction is incorrect:
           |
           v
   BASELINE CNN + RESNET50
           |
           v
   Secondary model results
           |
           v
       MYSQL + FRONTEND
```

# 13. Backend: FastAPI

FastAPI is a Python framework for creating APIs. An API allows different parts of an application to communicate.

In this project, JavaScript sends requests to FastAPI. FastAPI processes those requests and returns results, usually as JSON.

The main backend file is:

`backend/main.py`

The backend also creates two storage directories:

- `backend/storage/uploads/`
- `backend/storage/gradcam/`

These are used for uploaded X-ray files and generated Grad-CAM overlays.

## Main routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the frontend's `index.html` page |
| `/predict` | POST | Receives an image and returns the primary prediction and Grad-CAM URLs |
| `/feedback` | POST | Saves user feedback and, when needed, runs the secondary models |

## What is an HTTP POST request?

POST is commonly used when a client needs to send data to a server. The frontend uses POST to upload an image and submit feedback.

## What is JSON?

JSON is a text-based data format used to exchange structured information. The backend returns prediction information such as the prediction ID, class, confidence and image URLs as JSON.

# 14. How Image Prediction Works

The image prediction logic is implemented in:

`backend/prediction.py`

The main function is `predict_image(image_bytes)`.

## Step-by-step process

1. The uploaded image bytes are passed to the preprocessing function.
2. TensorFlow decodes the image into three colour channels.
3. The image is resized with padding to 224 × 224.
4. The image is converted to `float32`.
5. A batch dimension is added because the model expects a batch of images.
6. The primary MobileNetV2 model is loaded.
7. The model predicts a probability.
8. A threshold of 0.5 is used to select the predicted class.
9. Confidence is calculated for the selected class.
10. Pneumonia probability is returned separately.
11. Grad-CAM is generated for the predicted class.
12. The function returns the prediction details and Grad-CAM result.

## Understanding probability and confidence

The model's output is treated as the probability of the PNEUMONIA class.

Let the output probability be `p`.

- If `p >= 0.5`, the predicted class is PNEUMONIA.
- If `p < 0.5`, the predicted class is NORMAL.

The displayed confidence is the probability associated with the selected class:

- For PNEUMONIA: `confidence = p`
- For NORMAL: `confidence = 1 - p`

Both are converted to percentages.

Example:

If the model returns `p = 0.82`:

- Predicted class: PNEUMONIA
- Pneumonia probability: 82%
- Confidence in the selected class: 82%

If the model returns `p = 0.18`:

- Predicted class: NORMAL
- Pneumonia probability: 18%
- Confidence in the selected class: 82%

Confidence is a model score. It is not a guarantee that the prediction is correct.

# 15. Model Loading

The model-loading logic is in:

`backend/model_loader.py`

The application uses saved `.keras` files instead of retraining models whenever the application starts.

Model paths:

| Model key | Saved model path |
|---|---|
| `mobilenetv2` | `mobilenetv2_results/mobilenetv2_final_model.keras` |
| `baseline_cnn` | `baseline_cnn_results/baseline_cnn_final.keras` |
| `resnet50` | `resnet50_results/resnet50_final_model.keras` |

## Why use lazy loading and caching?

Loading a neural network can take time and memory.

The model loader keeps a dictionary named `models`. When a model is requested:

1. It checks whether the model is already loaded.
2. If it is loaded, the existing model object is returned.
3. If it is not loaded, the model file is checked and loaded.
4. The loaded model is stored in the dictionary for reuse.

This is called caching. It avoids repeatedly loading the same model for every request.

MobileNetV2 is loaded for the primary prediction. The Baseline CNN and ResNet50 are loaded when the secondary-model workflow requires them.

# 16. Frontend

The frontend is built with standard web technologies:

- `frontend/index.html` — page structure and content.
- `frontend/style.css` — visual design and responsive styling.
- `frontend/script.js` — user interactions and communication with the backend.

The interface is branded as **PneumoScan — AI-Assisted Chest X-ray Analysis**.

Its main responsibilities are:

1. Allow the user to select an X-ray image.
2. Send the image to the `/predict` endpoint.
3. Display the predicted class.
4. Display confidence and pneumonia probability.
5. Display the uploaded image and Grad-CAM overlay.
6. Allow the user to confirm or disagree with the prediction.
7. Ask for a suggested class when the user marks a prediction incorrect.
8. Display secondary-model results when the backend returns them.

The frontend does not train models. It only provides the user interface and communicates with the backend.

# 17. MySQL Database

MySQL is used to store the structured records generated by the application.

The database connection and query functions are implemented in:

`backend/database.py`

The connection settings are read from the root `.env` file using `python-dotenv`.

The application expects these environment variable names:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_mysql_username
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=your_database_name
```

Use your own local values. Do not publish real database passwords or secrets in GitHub.

## 17.1 Predictions table

The `predictions` table stores the primary prediction record.

The fields used by the application include:

| Field | Purpose |
|---|---|
| `prediction_id` | Unique identifier for a prediction |
| `image_path` | Location of the uploaded X-ray image |
| `gradcam_path` | Location of the Grad-CAM overlay |
| `predicted_class` | Primary model's predicted class |
| `confidence` | Confidence percentage for the selected class |
| `pneumonia_probability` | Model's PNEUMONIA probability |

The prediction ID is generated by the backend using a UUID.

## 17.2 Feedback table

The `feedback` table stores the user's response to the primary prediction.

Fields used by the application:

| Field | Purpose |
|---|---|
| `prediction_id` | Links feedback to the prediction |
| `is_correct` | Whether the user says the prediction is correct |
| `suggested_class` | User's suggested class when the prediction is marked incorrect |

The suggested class is user-provided feedback. It is not automatically treated as a verified label.

## 17.3 Model predictions table

The `model_predictions` table stores the secondary-model outputs.

Fields used by the application:

| Field | Purpose |
|---|---|
| `prediction_id` | Links the result to the original prediction |
| `model_name` | Identifies the secondary model |
| `predicted_class` | Secondary model's predicted class |
| `confidence` | Confidence percentage for that model's selected class |
| `pneumonia_probability` | That model's PNEUMONIA probability |

## 17.4 Why store image paths instead of image bytes?

The image files are stored in the backend's controlled storage folders. MySQL stores their paths.

This keeps large image files outside the relational tables while allowing each prediction record to refer to its image and Grad-CAM output.

## 17.5 Database helper functions

| Function | Purpose |
|---|---|
| `get_db_connection()` | Creates a MySQL connection using environment settings |
| `save_prediction()` | Inserts the primary prediction record |
| `save_feedback()` | Inserts user feedback |
| `save_model_predictions()` | Inserts the secondary-model outputs |
| `get_prediction_image_path()` | Retrieves the saved image path for a prediction ID |

The write operations commit their changes and close database resources. The project's updated transaction-handling implementation also uses rollback when a write operation fails.

# 18. Feedback and Secondary Model Workflow

The feedback feature is one of the application's additional workflows.

The primary model is MobileNetV2. The other two models are not automatically required for every image.

## Case A: User confirms the prediction

1. The frontend sends the prediction ID and `is_correct = true`.
2. The backend checks that the prediction ID exists.
3. The backend saves the feedback.
4. The backend returns a confirmation response.
5. The secondary models are not run.

## Case B: User marks the prediction incorrect

1. The frontend sends the prediction ID and `is_correct = false`.
2. The frontend also sends a suggested class: NORMAL or PNEUMONIA.
3. The backend validates the feedback.
4. The backend saves the feedback.
5. The backend retrieves the original uploaded image path.
6. The saved image is read.
7. The Baseline CNN and ResNet50 are loaded if they are not already cached.
8. Both models make predictions.
9. Their predicted classes, confidence values and pneumonia probabilities are saved in MySQL.
10. The secondary predictions are returned to the frontend.

## Why use this workflow?

It demonstrates how multiple trained models can be integrated into one application and how a user feedback event can trigger additional model evaluation.

However, the secondary models are not an independent medical review. Their agreement with one another or with the user's suggested class does not establish a medically correct label.

# 19. Complete Application Workflow

The following sequence connects the machine-learning work to the final application.

## During model development

```text
Kaggle Chest X-ray Dataset
          |
          v
Dataset Inspection and EDA
          |
          v
Duplicate Checking and Cleaning
          |
          v
Train / Validation / Test Split
          |
          v
Image Preprocessing
          |
          v
Train Baseline CNN, MobileNetV2 and ResNet50
          |
          v
Evaluate Models on Test Data
          |
          v
Compare Metrics and Confusion Matrices
          |
          v
Select MobileNetV2 as Primary Model
          |
          v
Save Trained Models and Evaluation Results
```

## During application use

```text
User selects a chest X-ray
          |
          v
Frontend sends image to FastAPI
          |
          v
Backend validates and preprocesses image
          |
          v
MobileNetV2 predicts the class
          |
          v
Grad-CAM creates a visual overlay
          |
          v
Backend saves image and prediction record
          |
          v
Frontend displays result
          |
          v
User submits feedback
          |
          +-----------------------------+
          |                             |
     Prediction confirmed         Prediction marked incorrect
          |                             |
          v                             v
    Save feedback              Run Baseline CNN and ResNet50
                                        |
                                        v
                              Save secondary predictions
                                        |
                                        v
                              Return results to frontend
```

# 20. Project Directory Structure

The following is a simplified view of the meaningful project structure. It intentionally does not list every dataset image or virtual-environment package.

```text
Pneumonia Detection/
│
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── main.py
│   ├── model_loader.py
│   ├── prediction.py
│   ├── requirements.txt
│   └── storage/
│       ├── uploads/
│       └── gradcam/
│
├── baseline_cnn_results/
│   ├── baseline_cnn_final.keras
│   ├── evaluation_metrics.json
│   ├── classification_report.json
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── test_predictions.csv
│   └── training history and logs
│
├── datasets/
│   └── chest_xray/
│       ├── train/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       ├── val/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       └── test/
│           ├── NORMAL/
│           └── PNEUMONIA/
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── gradcam_results/
│   ├── sample visualizations
│   ├── batch results
│   └── result CSV files
│
├── manifests/
│   ├── chest_xray_manifest.csv
│   ├── train_manifest.csv
│   ├── val_manifest.csv
│   └── test_manifest.csv
│
├── mobilenetv2_results/
│   ├── mobilenetv2_final_model.keras
│   ├── model metrics and reports
│   ├── confusion matrices
│   ├── learning curves
│   ├── training histories
│   └── prediction files
│
├── Notebooks/
│   ├── EDA & baseline_cnn.ipynb
│   ├── Final_Model_Evaluation.ipynb
│   ├── GradCAM_Visualization.ipynb
│   ├── MobileNetV2_Experiment.ipynb
│   └── ResNet50_Experiment.ipynb
│
├── resnet50_results/
│   ├── resnet50_final_model.keras
│   ├── model metrics and reports
│   ├── confusion matrices
│   ├── learning curves
│   └── training histories
│
├── .env
├── .gitignore
├── docs/screenshots/
├── Dockerfile
├── .dockerignore
├── .env.example
├── final_model_comparison.csv
├── final_model_selection.json
├── gradcam_utils.py
├── LICENSE
├── README.md
├── requirements_tf210.txt
└── DOCUMENTATION.md
```

Some generated files and runtime folders may not be present in a fresh GitHub checkout. The dataset, environment variables, trained model artifacts and storage folders need to be handled according to the setup instructions and repository distribution plan.

# 21. Environment Setup and Running the Project

These steps describe the local Windows development setup used for the project. They assume that Python 3.10.11, the required TensorFlow environment and MySQL are available.

## 21.1 Activate the virtual environment

From the project root in PowerShell:

```powershell
.\.venv_tf210\Scripts\Activate.ps1
```

The terminal should show the environment name, for example:

```text
(.venv_tf210) PS C:\...\Pnuemonia Detection>
```

## 21.2 Install backend dependencies

The backend dependency file is:

`backend/requirements.txt`

Install it from the project root:

```powershell
pip install -r backend/requirements.txt
```

The root-level TensorFlow environment requirements file is:

`requirements_tf210.txt`

Use the dependency file appropriate to the environment being prepared. Avoid installing packages into a different Python interpreter by mistake.

## 21.3 Configure MySQL

1. Start the MySQL server.
2. Create the project database if it does not already exist.
3. Ensure the required tables are created.
4. Add the local connection values to the root `.env` file.
5. Do not commit `.env` to GitHub.

The table names used by the Python code are:

- `predictions`
- `feedback`
- `model_predictions`

The exact SQL schema should be maintained alongside the database setup instructions if the schema is distributed separately.

## 21.4 Check trained model files

The model loader expects these exact paths:

```text
mobilenetv2_results/mobilenetv2_final_model.keras
baseline_cnn_results/baseline_cnn_final.keras
resnet50_results/resnet50_final_model.keras
```

If a model file is missing, the model loader raises a file-not-found error. The application does not train a replacement model automatically.

## 21.5 Run the backend

Run this command from the project root:

```powershell
uvicorn backend.main:app --reload
```

The backend should start using Uvicorn. Open the local server address shown in the terminal to access the application.

The API documentation generated by FastAPI is normally available at:

```text
/docs
```

For a local server running on the default port, the address is:

```text
http://127.0.0.1:8000/docs
```

# 22. Important Concepts to Revise

This section is intended as a quick study guide.

| Concept | Meaning in this project |
|---|---|
| Image classification | Predicting a class label from an image |
| Binary classification | Classification between two classes |
| CNN | Neural network designed to learn image features |
| Transfer learning | Reusing knowledge from a previously trained model |
| MobileNetV2 | Efficient CNN architecture selected as the primary model |
| ResNet50 | Deep residual CNN used as a comparison and secondary model |
| Epoch | One complete pass through the training data |
| Batch size | Number of samples processed before a training update |
| Learning rate | Controls the size of model weight updates |
| Overfitting | When a model learns training-specific patterns but generalizes poorly |
| Validation set | Data used to monitor and guide training |
| Test set | Held-out data used for final evaluation |
| Precision | How many predicted positives are actually positive in the evaluation labels |
| Recall | How many actual positives are correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Measures class separation across classification thresholds |
| Confusion matrix | Table of correct and incorrect class predictions |
| Grad-CAM | Visual method for examining regions that influenced a CNN output |
| API | Interface through which software components communicate |
| FastAPI | Python framework used to create the backend API |
| Endpoint | A specific API route such as `/predict` |
| JSON | Format used to exchange structured data |
| UUID | Identifier designed to be unique, used for prediction records |
| MySQL | Relational database used to store application records |
| Environment variable | Configuration value kept outside the source code |
| Model caching | Keeping a loaded model in memory for reuse |

## Questions to test your understanding

1. Why is this a binary classification problem?
2. Why was the dataset divided into training, validation and test sets?
3. What problem can class imbalance create?
4. Why is accuracy not enough to evaluate a classifier?
5. What is the difference between precision and recall?
6. What does a false negative mean in this project?
7. Why were three different models trained?
8. Why was MobileNetV2 selected as the primary model?
9. What is transfer learning?
10. What does a residual connection do in ResNet?
11. Why must inference preprocessing match training preprocessing?
12. What does Grad-CAM show, and what does it not prove?
13. Why does the backend load saved models instead of training them for every request?
14. Why is the model cached after loading?
15. What is the role of FastAPI?
16. Why does the frontend communicate with the backend instead of loading the model itself?
17. Why are image paths stored in MySQL instead of image bytes?
18. What happens when a user marks a prediction as incorrect?
19. Why is user feedback not automatically ground truth?
20. Why should `.env` and virtual-environment folders not be committed to GitHub?

# 23. Testing Performed

The integrated application was tested using the following scenarios:

- Uploading a valid NORMAL X-ray.
- Uploading a valid PNEUMONIA X-ray.
- Displaying the predicted class.
- Displaying confidence and pneumonia probability.
- Generating and displaying Grad-CAM.
- Submitting feedback that confirms the prediction.
- Submitting feedback that marks the prediction incorrect.
- Running and displaying the secondary-model outputs.
- Refreshing the application.
- Checking that prediction and feedback records are saved in MySQL.

The user also reported testing the upload validation and file-size restriction. The configured application behaviour includes accepting JPEG and PNG images and a 10 MB upload limit.

These tests check that the software workflow works. They do not establish clinical safety or diagnostic accuracy.

# 24. Limitations and Responsible Use

The following limitations are important when interpreting the project:

1. **Not clinically validated:** The models were developed as an educational machine-learning project and have not been validated for clinical use.
2. **Dataset limitations:** Public datasets may contain collection biases, label noise and differences from real-world clinical data.
3. **Patient-level split limitation:** The project used image-level splitting because complete patient identifiers were not available for all images. Related images may therefore cross split boundaries.
4. **Class imbalance:** The dataset contains more PNEUMONIA images than NORMAL images.
5. **Model confidence:** A high confidence score does not guarantee a correct prediction.
6. **Grad-CAM limitations:** A heatmap is an explanation aid, not a medical finding or proof of model reasoning.
7. **User feedback:** A user's suggested class is not a verified clinical label.
8. **Model agreement:** Agreement between multiple models does not establish a correct diagnosis.
9. **Generalization:** Performance on this dataset does not guarantee performance on images from different hospitals, equipment, populations or acquisition settings.

The application must not be used to make medical decisions. Users should consult qualified healthcare professionals for medical assessment.

# 25. Possible Future Improvements

Potential future work includes:

- Evaluate the models using patient-level splits where reliable patient identifiers are available.
- Test on an independent dataset from a different source.
- Improve class balance and evaluate suitable sampling or weighting methods.
- Add automated tests for API validation and database operations.
- Improve monitoring and structured logging.
- Add authentication and access control if the application is made available to multiple users.
- Define retention and deletion policies for uploaded medical images.
- Improve model calibration and report calibration metrics.
- Add more detailed model comparison visualizations.
- Package model artifacts using an appropriate release or large-file storage strategy.
- Improve deployment configuration and operational security.

These are possible improvements, not claims about features already implemented.

# 26. Quick Revision Summary

If you need to revise the whole project quickly, remember this sequence:

1. The project uses a public chest X-ray dataset with NORMAL and PNEUMONIA classes.
2. The original dataset had 5,856 images. After duplicate removal, 5,824 remained.
3. The data was split into training, validation and test sets using image-level stratification.
4. Three models were trained: Baseline CNN, MobileNetV2 and ResNet50.
5. Their performance was compared using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices.
6. MobileNetV2 was selected as the primary model.
7. The trained models were saved as `.keras` files.
8. Grad-CAM was added to visualize regions that influenced the primary model's output.
9. FastAPI provides the backend endpoints.
10. HTML, CSS and JavaScript provide the frontend.
11. MySQL stores prediction records, feedback and secondary-model results.
12. Uploaded images and Grad-CAM overlays are stored as files; their paths are recorded in MySQL.
13. When feedback says the primary prediction is incorrect, the Baseline CNN and ResNet50 are run.
14. The application is an educational prototype, not a clinically validated diagnostic system.

---

## Main files to remember

| File | What to look at it for |
|---|---|
| `Notebooks/EDA & baseline_cnn.ipynb` | Dataset exploration and Baseline CNN work |
| `Notebooks/MobileNetV2_Experiment.ipynb` | MobileNetV2 experiments |
| `Notebooks/ResNet50_Experiment.ipynb` | ResNet50 experiments |
| `Notebooks/Final_Model_Evaluation.ipynb` | Final evaluation and comparison |
| `Notebooks/GradCAM_Visualization.ipynb` | Grad-CAM experiments and visualizations |
| `gradcam_utils.py` | Grad-CAM implementation used by the application |
| `backend/main.py` | API routes and application workflow |
| `backend/prediction.py` | Image preprocessing and model inference |
| `backend/model_loader.py` | Loading and caching saved models |
| `backend/database.py` | MySQL connection and database operations |
| `frontend/index.html` | Frontend structure |
| `frontend/style.css` | Frontend styling |
| `frontend/script.js` | Frontend interactions and API calls |

**End of document.**
