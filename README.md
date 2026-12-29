# PneumoScan — AI-Assisted Chest X-ray Analysis

**PneumoScan** is an educational deep-learning application that analyzes chest X-ray images and predicts whether an image is classified as **NORMAL** or **PNEUMONIA**. It uses a trained MobileNetV2 model as its primary predictor and provides a Grad-CAM visualization to help users inspect image regions that influenced the prediction.

The project also includes two additional models—Baseline CNN and ResNet50—which can be evaluated when a user submits feedback that the primary prediction is incorrect.

> **Medical disclaimer:** PneumoScan is an educational and research prototype. It is not a medical device, has not been clinically validated, and must not be used to diagnose, rule out, or treat any medical condition. AI predictions and Grad-CAM visualizations are not a substitute for assessment by a qualified healthcare professional.

## Live Application

**Try PneumoScan:** [Open Live Application](YOUR_LIVE_APPLICATION_URL)

Explore the AI-assisted chest X-ray analysis interface and its prediction, Grad-CAM visualization, and feedback features.

> **Note:** This application is an educational and research prototype, not a clinically validated diagnostic tool. Its predictions should not be used as a substitute for professional medical evaluation.

---

## Application Screenshots

### Home Page
![PneumoScan Home Page](/docs/screenshots/home-page.png)

### Prediction Results
![PneumoScan Prediction Results](/docs/screenshots/prediction-result.png)

### Grad-CAM Visualization
![PneumoScan Grad-CAM Visualization](/docs/screenshots/gradcam-visualization.png)

### Feedback Section
![PneumoScan Feedback Section](/docs/screenshots/feedback-section.png)

## Project Highlights

- Binary chest X-ray classification: `NORMAL` or `PNEUMONIA`.
- Three trained deep-learning models: MobileNetV2, Baseline CNN, and ResNet50.
- MobileNetV2 is used for the primary prediction workflow.
- Grad-CAM overlay visualization for the primary model.
- Feedback workflow for users to indicate whether a prediction appears correct.
- Secondary-model predictions (Baseline CNN and ResNet50) when feedback indicates that the primary prediction is incorrect.
- FastAPI backend with a browser-based HTML, CSS, and JavaScript frontend.
- MySQL persistence for prediction records, feedback, and secondary-model outputs.
- Uploaded images and Grad-CAM visualizations are stored as files; their paths are recorded in the database.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | TensorFlow, Keras |
| Models | MobileNetV2, Baseline CNN, ResNet50 |
| Explainability | Grad-CAM |
| Backend API | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Image processing | OpenCV, NumPy |
| Database | MySQL, mysql-connector-python |
| Configuration | python-dotenv |
| Experimentation | Jupyter Notebook |

## Dataset

The project uses the **Chest X-Ray Images (Pneumonia)** dataset by Paul Mooney, available on Kaggle:

- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Original dataset size: 5,856 images
- Original class counts:
  - NORMAL: 1,583
  - PNEUMONIA: 4,273

After duplicate removal, the working dataset contained **5,824 images**:

| Class | Images |
|---|---:|
| NORMAL | 1,579 |
| PNEUMONIA | 4,245 |
| **Total** | **5,824** |

The cleaned dataset was divided using an image-level stratified split:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,263 | 3,396 | 4,659 |
| Validation | 158 | 424 | 582 |
| Testing | 158 | 425 | 583 |
| **Total** | **1,579** | **4,245** | **5,824** |

**Important dataset limitation:** The split is image-level, not patient-level. Patient identifiers were not available for all images, so patient-level separation and the possibility of related images appearing across splits could not be fully verified. This may affect how well the reported evaluation results represent performance on entirely unseen patients.

The dataset is not included in this repository by default. Download it from Kaggle and arrange it in the expected directory structure before running the training notebooks. The deployed application also requires the trained model files described below.

## Model Evaluation

Three models were trained and evaluated on the test set. The reported results are:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 93.48% | 93.48% | 97.88% | 95.63% | 97.52% |
| MobileNetV2 | **95.37%** | 96.28% | 97.41% | **96.84%** | 98.66% |
| ResNet50 | 93.48% | 97.54% | 93.41% | 95.43% | **98.71%** |

MobileNetV2 was selected as the primary model based on its overall test-set performance, including the highest accuracy and F1-score among the three models.

These are results on the project's existing test split; they should not be interpreted as evidence of clinical performance or generalization to every hospital, scanner, population, or imaging condition.

## Application Workflow

1. A user opens PneumoScan in a web browser and selects a chest X-ray image.
2. The frontend sends the image to the FastAPI `/predict` endpoint.
3. The backend preprocesses the image and passes it to the MobileNetV2 primary model.
4. The model returns a predicted class and probability-derived confidence values.
5. Grad-CAM is generated for the primary prediction.
6. The uploaded image, Grad-CAM output, prediction, and associated paths are saved.
7. The frontend displays the prediction, confidence information, and Grad-CAM visualization.
8. The user can submit feedback:
   - If the user confirms the prediction, the feedback is saved.
   - If the user indicates that the prediction is incorrect and supplies a suggested class, the backend evaluates the saved image with Baseline CNN and ResNet50 and stores their outputs.

User feedback and agreement between models are **not verified medical ground truth**. The application does not use feedback to establish a confirmed diagnosis.

## Project Structure

The following is a simplified view of the main project files and directories. Generated artifacts and individual dataset images are omitted.

```text
Pnuemonia Detection/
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
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── datasets/
│   └── chest_xray/
│       ├── train/
│       ├── val/
│       └── test/
├── manifests/
├── baseline_cnn_results/
├── mobilenetv2_results/
├── resnet50_results/
├── gradcam_results/
├── Notebooks/
│   ├── EDA & baseline_cnn.ipynb
│   ├── MobileNetV2_Experiment.ipynb
│   ├── ResNet50_Experiment.ipynb
│   ├── GradCAM_Visualization.ipynb
│   └── Final_Model_Evaluation.ipynb
├── gradcam_utils.py
├── docs/screenshots/
├── requirements_tf210.txt
├── .env.example
├── Dockerfile
├── .dockerignore
├── .gitignore
├── LICENSE
├── DOCUMENTATION.md
└── README.md
```

### Important files

- `backend/main.py` — FastAPI application, frontend serving, prediction and feedback endpoints.
- `backend/prediction.py` — image preprocessing, primary prediction, and secondary-model prediction logic.
- `backend/model_loader.py` — model paths and lazy model loading.
- `backend/database.py` — MySQL connection and database write/read functions.
- `gradcam_utils.py` — Grad-CAM visualization generation.
- `frontend/` — browser interface.
- `Notebooks/` — notebooks used for exploration, model experiments, visualization, and evaluation.
- `*_results/` — saved model files and experiment/evaluation artifacts.
- `DOCUMENTATION.md` — detailed project notes and learning reference.

## System Architecture

The following diagram illustrates the overall architecture of PneumoScan, including the frontend, backend, deep-learning models, Grad-CAM visualization, database, and image storage.

```mermaid
flowchart TD
    A[User] --> B[Web Browser]
    B --> C[Frontend: HTML, CSS, JavaScript]

    C <--> D[FastAPI Backend]

    D --> E[Image Upload Validation]
    E --> F[Model-Specific Preprocessing]

    F --> G[MobileNetV2: Primary Model]
    F --> H[Baseline CNN: Comparison Model]
    F --> I[ResNet50: Comparison Model]

    G --> J[Prediction Results]
    H --> J
    I --> J

    G --> K[Grad-CAM Generation]

    D --> L[Local Image Storage]
    D --> M[(MySQL Database)]

    J --> C
    K --> C
    M --> D
```

## Setup and Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/rahulgupta7778/PneumoScan.git
cd PneumoScan
```

### 2. Create and activate a virtual environment

The project was developed with Python 3.10.11 and TensorFlow 2.10.0.

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv_tf210
.\.venv_tf210\Scripts\Activate.ps1
```

If PowerShell blocks activation, review your local execution-policy settings or activate the environment using the appropriate command for your terminal.

### 3. Install dependencies

From the project root:

```bash
pip install --upgrade pip
pip install -r requirements_tf210.txt
```

The backend also contains `backend/requirements.txt`. Use the root environment requirements for the project environment and check that the installed package versions are compatible.

### 4. Add the dataset and trained models

Place the dataset under:

```text
datasets/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The application expects these trained model files at the following paths:

```text
mobilenetv2_results/mobilenetv2_final_model.keras
baseline_cnn_results/baseline_cnn_final.keras
resnet50_results/resnet50_final_model.keras
```

The model loader uses these paths to load the models when required. If model files are not distributed with the repository, obtain them from the project owner or reproduce them using the notebooks and project artifacts.

### 5. Configure MySQL

Install and start MySQL, create a database for the application, and create the tables expected by the backend:

- `predictions`
- `feedback`
- `model_predictions`

Create a `.env` file in the project root. Do not commit this file or share its passwords.

Example configuration:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_mysql_username
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=your_database_name
```

The backend reads these values from the root `.env` file. The database schema must contain the columns used by the application code.

### 6. Start the FastAPI application

Run the command from the project root:

```bash
uvicorn backend.main:app --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

FastAPI's interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

Stop the development server with `Ctrl + C`.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serves the frontend application. |
| `POST` | `/predict` | Accepts a JPEG or PNG image and returns the primary model prediction and Grad-CAM asset URLs. |
| `POST` | `/feedback` | Saves user feedback and, for incorrect predictions, runs the two secondary models. |

### Prediction request

The `/predict` endpoint accepts an uploaded image as multipart form data using the field name `file`.

The response includes a prediction identifier, predicted class, confidence, pneumonia probability, and URLs for the uploaded image and Grad-CAM visualization.

### Feedback request

The `/feedback` endpoint accepts JSON in this form:

```json
{
  "prediction_id": "prediction-uuid",
  "is_correct": false,
  "suggested_class": "NORMAL"
}
```

`suggested_class` is required when `is_correct` is `false` and should be omitted or set to `null` when `is_correct` is `true`.

## Database Overview

The backend uses three tables:

- **`predictions`** — stores the prediction identifier, image and Grad-CAM paths, primary predicted class, confidence, and pneumonia probability.
- **`feedback`** — stores the prediction identifier, whether the user marked the prediction as correct, and an optional suggested class.
- **`model_predictions`** — stores the secondary model name, predicted class, confidence, and pneumonia probability associated with a prediction.

Image files are stored in the backend storage directory. MySQL stores their paths rather than the image binaries.

Refer to the backend database code and your MySQL schema for the exact column definitions and constraints.

## Notebooks and Reproducibility

The notebooks document the main experimentation stages:

1. Exploratory analysis and Baseline CNN.
2. MobileNetV2 experiment.
3. ResNet50 experiment.
4. Grad-CAM visualization.
5. Final model evaluation and comparison.

The `manifests/` and model result directories contain supporting split information, predictions, histories, metrics, and visualizations. Keep these artifacts when they are needed to reproduce or review the experiments.

## Limitations and Future Work

### Current limitations

- The project is an educational prototype and is not clinically validated.
- The dataset split is image-level rather than fully patient-level.
- Dataset composition and image acquisition conditions may limit generalization.
- Grad-CAM is an explanatory visualization, not proof that the model used medically meaningful evidence.
- A high model confidence score does not guarantee that a prediction is correct.
- User feedback and agreement between models do not establish a verified diagnosis.

### Possible future improvements

- Evaluate on an independent, patient-level dataset from a different source.
- Perform external validation across different imaging settings and populations.
- Improve input-quality checks and monitoring for out-of-distribution images.
- Add authentication, access control, retention policies, and stronger privacy safeguards before handling real patient data.
- Add automated tests, structured logging, and deployment monitoring.
- Review model calibration and class-specific error patterns with qualified domain experts.

## Responsible Use

Use only images that you are permitted to process. Do not upload identifiable patient information to an unapproved environment. Do not use this application to make clinical decisions. Any real medical concern should be discussed with a qualified healthcare professional.

## Developer

**Developed by Rahul Gupta**

---

## License

This project includes an MIT License for the original project code, subject to the terms in the `LICENSE` file. The license for the dataset and any third-party assets is separate; consult their respective terms before redistribution or reuse.
