# PneumoScan — AI-Assisted Chest X-ray Analysis

**PneumoScan** is an educational deep-learning web application that classifies chest X-ray images as `NORMAL` or `PNEUMONIA`. The deployed application uses **MobileNetV2 as its only active inference model** and generates a Grad-CAM visualization to help users inspect image regions that influenced the model output.

> **Medical disclaimer:** PneumoScan is an educational and research prototype. It is not a medical device, has not been clinically validated, and must not be used to diagnose, rule out, or treat any medical condition. Its predictions and Grad-CAM visualizations are not a substitute for assessment by a qualified healthcare professional.

## Live Application

**[Open PneumoScan](https://pneumoscan-ug68.onrender.com)**

The public application is deployed on Render. The deployed service may take some time to wake up after an idle period, depending on the hosting plan.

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
- MobileNetV2 is the **only model loaded for live application inference**.
- Grad-CAM overlay generation for the primary model.
- Upload validation for JPEG and PNG images, with a 10 MB upload limit.
- Feedback submission for users to indicate whether a prediction appears correct.
- Feedback is stored directly; submitting feedback does **not** run Baseline CNN or ResNet50.
- Supabase Storage stores uploaded X-ray images and generated Grad-CAM overlays.
- TiDB Cloud (MySQL-compatible) stores structured prediction and feedback records, including storage object paths.
- FastAPI backend and vanilla HTML, CSS, and JavaScript frontend.
- Docker-based deployment on Render.

## Technology Stack

| Area | Technologies |
|---|---|
| Language and runtime | Python 3.10.11 |
| Deep learning | TensorFlow 2.10.0, Keras |
| Active inference model | MobileNetV2 |
| Explainability | Grad-CAM |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Image processing | TensorFlow image operations, OpenCV, NumPy |
| Database | TiDB Cloud (MySQL-compatible), mysql-connector-python |
| Object storage | Supabase Storage (`pneumoscan-images` bucket) |
| Configuration | Environment variables / python-dotenv where used locally |
| Packaging and hosting | Docker, Render |
| Model development | Jupyter Notebook, TensorFlow/Keras |

## Dataset and Model Development

The training and evaluation work used the **Chest X-Ray Images (Pneumonia)** dataset by Paul Mooney, available on Kaggle:

- [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Original dataset: 5,856 images (1,583 NORMAL and 4,273 PNEUMONIA).
- After the project's duplicate-removal stage: 5,824 images (1,579 NORMAL and 4,245 PNEUMONIA).

The cleaned dataset was divided using an image-level stratified split:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,263 | 3,396 | 4,659 |
| Validation | 158 | 424 | 582 |
| Testing | 158 | 425 | 583 |
| **Total** | **1,579** | **4,245** | **5,824** |

Three models were trained and evaluated during experimentation. The test-set results are:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 93.48% | 93.48% | 97.88% | 95.63% | 97.52% |
| MobileNetV2 | **95.37%** | 96.28% | 97.41% | **96.84%** | 98.66% |
| ResNet50 | 93.48% | **97.54%** | 93.41% | 95.43% | **98.71%** |

MobileNetV2 was selected for the deployed inference path based on its overall test-set performance, including the highest accuracy and F1-score among the compared models. Baseline CNN and ResNet50 remain part of the offline experimentation and comparison history; they are not loaded or executed by the deployed application.

**Dataset limitation:** The split is image-level, not patient-level. Complete patient identifiers were not available for all images, so related images may occur across splits. The reported metrics are dataset-specific and do not establish clinical performance or generalization to unseen hospitals, scanners, populations, or imaging conditions.

## Current Application Workflow

1. The user selects a JPEG or PNG chest X-ray image in the browser (maximum upload size: 10 MB).
2. The frontend sends the image to the FastAPI `POST /predict` endpoint.
3. The backend validates the upload and preprocesses the image to the model's 224 × 224 RGB input format.
4. The cached MobileNetV2 model produces the PNEUMONIA probability. A 0.5 threshold determines the predicted class; the backend derives selected-class confidence.
5. Grad-CAM is generated for the primary prediction.
6. The original image and Grad-CAM output are uploaded to the Supabase Storage bucket `pneumoscan-images`.
7. The prediction record, confidence values, and image storage paths are saved in TiDB Cloud.
8. The frontend displays the class, confidence, pneumonia probability, original image, and Grad-CAM result.
9. The user may submit feedback. The backend validates the prediction reference and saves the feedback in TiDB. It does not run any additional model.

User feedback is an opinion supplied through the interface, not verified medical ground truth. It is not used to retrain the model or establish a confirmed diagnosis.

## System Architecture

```mermaid
flowchart TD
    U[User] --> B[Web Browser]
    B --> F[Frontend: HTML, CSS, JavaScript]
    F <--> API[FastAPI Backend on Render]
    API --> V[Validate JPEG/PNG and 10 MB limit]
    V --> P[Preprocess to 224 × 224 RGB]
    P --> M[MobileNetV2: sole active inference model]
    M --> R[Class, confidence and pneumonia probability]
    M --> G[Grad-CAM generation]
    API --> S[Supabase Storage: original X-ray and Grad-CAM]
    API --> DB[(TiDB Cloud: predictions and feedback)]
    R --> F
    G --> F
```

## Project Structure

```text
Pnuemonia Detection/
├── backend/
│   ├── __init__.py
│   ├── database.py          # TiDB/MySQL-compatible database operations
│   ├── main.py              # FastAPI routes and application orchestration
│   ├── model_loader.py      # Lazy loading/caching of MobileNetV2 only
│   ├── prediction.py        # Preprocessing, prediction and Grad-CAM flow
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── mobilenetv2_results/
│   └── mobilenetv2_final_model.keras
├── Notebooks/               # Model experiments and evaluation
├── docs/screenshots/
├── gradcam_utils.py
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements_tf210.txt
├── DOCUMENTATION.md
└── README.md
```

Training notebooks and historical result folders may include Baseline CNN and ResNet50 artifacts. The deployment image intentionally includes only the final MobileNetV2 model to reduce its memory and image footprint. The exact repository contents can vary; generated datasets, virtual environments, secrets, and intermediate artifacts are not required in the production container.

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serves the frontend application. |
| `POST` | `/predict` | Validates an uploaded image, runs MobileNetV2, generates Grad-CAM, stores image assets and saves the prediction record. |
| `POST` | `/feedback` | Validates and saves user feedback only; no secondary inference is performed. |

FastAPI's interactive API documentation is available at `/docs` on the running service.

### Feedback behaviour

The feedback request references the existing `prediction_id` and includes `is_correct`. When the user marks the prediction incorrect, a valid `suggested_class` (`NORMAL` or `PNEUMONIA`) is required. The backend stores this feedback and returns a confirmation. It does not run Baseline CNN or ResNet50. A successful feedback response includes `feedback_saved: true` and `secondary_models_run: false` for frontend compatibility.

## Storage and Database

- **Supabase Storage:** The `pneumoscan-images` bucket stores original uploaded X-ray images and Grad-CAM outputs. The backend stores object paths/identifiers rather than image binaries in the relational database.
- **TiDB Cloud:** The MySQL-compatible database stores prediction metadata and feedback. The `predictions` records include the prediction identifier, storage paths, predicted class, confidence, and pneumonia probability. The `feedback` table links user feedback to a prediction and may include a suggested class.
- The live application does not need the `model_predictions` table for its current inference/feedback workflow because secondary-model predictions are no longer generated.

Keep database credentials, Supabase service-role credentials, and other secrets in environment variables. Never commit `.env` or expose secret values in screenshots, logs, or source control. The Supabase bucket should remain configured according to the project's access requirements.

## Run Locally

The project was developed with Python 3.10.11 and TensorFlow 2.10.0. From the project root in Windows PowerShell:

```powershell
py -3.10 -m venv .venv_tf210
.\.venv_tf210\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_tf210.txt
```

Ensure the required environment variables for Supabase and TiDB are configured using your private local `.env` file and that the final model exists at:

```text
mobilenetv2_results/mobilenetv2_final_model.keras
```

Then start the API from the project root:

```powershell
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` in a browser. The interactive API documentation is at `http://127.0.0.1:8000/docs`. The application loads the saved model; it does not train a model during startup. Do not publish real credentials or the model file unless the repository's distribution policy allows it.

## Deployment

The production application is containerized with the root `Dockerfile` and deployed on Render. The Docker build copies the backend, frontend, required runtime files, and only `mobilenetv2_results/mobilenetv2_final_model.keras`. `.dockerignore` excludes training outputs and secondary-model folders from the build context. Supabase and TiDB configuration is supplied to the deployed service through environment variables in the hosting configuration.

Live URL: **https://pneumoscan-ug68.onrender.com**

## Limitations and Responsible Use

- The application is not clinically validated and must not be used for medical decisions.
- The image-level dataset split may not prevent patient-level leakage.
- Public dataset composition, label quality, and image acquisition conditions may limit generalization.
- Model confidence is a score, not a guarantee of correctness.
- Grad-CAM is an explanatory visualization, not medical segmentation or proof of reasoning.
- User feedback is not verified ground truth and is not used to update model weights.
- Use only images you are authorized to process. Do not upload identifiable patient information to an unapproved environment.

## Developer

**Developed by Rahul Gupta**

## License

This project includes an MIT License for the original project code, subject to the terms in `LICENSE`. Dataset and third-party asset licenses are separate; consult their respective terms before redistribution or reuse.
