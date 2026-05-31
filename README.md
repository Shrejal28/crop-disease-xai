# CropGuard AI — Crop Disease Detection with Explainability (XAI)

An end-to-end deep learning web application that detects plant diseases from leaf images using **EfficientNet-B2** trained on the **PlantVillage dataset** (38 classes), with **Grad-CAM** visual explanations to highlight the regions of the leaf that influenced the prediction.

---

## Screenshots

| Upload & Detect | Grad-CAM Heatmap |
|---|---|
| *<img width="1683" height="920" alt="Screenshot 2026-05-31 192250" src="https://github.com/user-attachments/assets/fa53aa36-d109-44f9-b549-614b591978ee" />
* | *<img width="1626" height="728" alt="Screenshot 2026-05-31 193547" src="https://github.com/user-attachments/assets/7a7f2add-b88e-4863-9f50-733166cc8cf3" />
* |

---

## Project Structure

```
crop-disease-xai/
├── backend/
│   ├── app.py                          ← Flask REST API
│   ├── model/
│   │   ├── train.py                    ← EfficientNet-B2 training script
│   │   ├── predict.py                  ← Inference module (loaded once)
│   │   ├── gradcam.py                  ← Grad-CAM explainability
│   │   └── efficientnet_b2_plantvillage.pth  ← trained weights (after training)
│   ├── utils/
│   │   └── preprocess.py               ← Image preprocessing helpers
│   └── requirements.txt
├── frontend/
│   ├── index.html                      ← Single-page UI (no build step)
│   ├── style.css
│   └── app.js
├── static/
│   └── uploads/                        ← Uploaded images stored here
├── notebook/
│   └── training.ipynb                  ← Full training + evaluation notebook
└── README.md
```

---

## Model Accuracy Results

| Metric | Value |
|---|---|
| Architecture | EfficientNet-B2 |
| Dataset | PlantVillage (38 classes) |
| Train / Val / Test split | 70% / 20% / 10% |
| Training epochs | 25 |
| Optimizer | Adam (lr=0.001, StepLR) |
| **Val Accuracy** | *97%* |
| **Test Accuracy** | *96.41%* |
| **Top-1 Confidence (avg)** | *96.4%* |

---

## Setup Instructions

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd crop-disease-xai
```

### 2. Create a Python virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

> **GPU users:** Install the CUDA-enabled PyTorch build first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```
> Then install the rest of the requirements.

---

## Download the PlantVillage Dataset

1. Create a free account at [Kaggle](https://www.kaggle.com).
2. Install the Kaggle CLI:
   ```bash
   pip install kaggle
   ```
3. Place your `kaggle.json` API token in `~/.kaggle/kaggle.json`.
4. Download and unzip:
   ```bash
   kaggle datasets download -d abdallahalidev/plantvillage-dataset
   unzip plantvillage-dataset.zip -d data/
   ```
5. Verify the structure:
   ```
   data/
   └── plantvillage dataset/
       └── color/
           ├── Apple___Apple_scab/
           ├── Apple___Black_rot/
           └── ... (38 folders total)
   ```

---

## Train the Model

```bash
cd crop-disease-xai
python backend/model/train.py --data_dir "data/plantvillage dataset/color"
```

This will:
- Train EfficientNet-B2 for 25 epochs
- Save the best model to `backend/model/efficientnet_b2_plantvillage.pth`
- Save training history to `backend/model/training_history.json`
- Print per-epoch train loss, val loss, and val accuracy

Alternatively, run the full training interactively in the notebook:
```bash
jupyter notebook notebook/training.ipynb
```

---

## Run the Flask API

```bash
cd crop-disease-xai/backend
python app.py
```

The API will start at `http://127.0.0.1:5000`.

---

## Open the Frontend

No build step required. Simply open the HTML file in your browser:

```
crop-disease-xai/frontend/index.html
```

Or serve it with Python's built-in server (avoids CORS issues on some browsers):

```bash
cd crop-disease-xai/frontend
python -m http.server 8080
# then open http://localhost:8080
```

---

## API Documentation

### `GET /health`

Liveness check.

```bash
curl http://127.0.0.1:5000/health
```

**Response:**
```json
{ "status": "ok" }
```

---

### `GET /classes`

Returns all 38 PlantVillage class names.

```bash
curl http://127.0.0.1:5000/classes
```

**Response:**
```json
{
  "classes": ["Apple___Apple_scab", "Apple___Black_rot", "..."],
  "count": 38
}
```

---

### `POST /predict`

Upload a leaf image and get the top-1 disease prediction.

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F "image=@/path/to/leaf.jpg"
```

**Response:**
```json
{
  "disease_name": "Tomato___Early_blight",
  "confidence": 94.37,
  "class_id": 29
}
```

| Field | Type | Description |
|---|---|---|
| `disease_name` | string | PlantVillage class label |
| `confidence` | float | Softmax probability × 100 |
| `class_id` | int | Index into the 38-class list |

---

### `POST /explain`

Upload a leaf image and receive a Grad-CAM heatmap overlay as a base64 PNG.

```bash
curl -X POST http://127.0.0.1:5000/explain \
  -F "image=@/path/to/leaf.jpg" \
  -F "class_id=29"
```

`class_id` is optional — omit it to explain the predicted class automatically.

**Response:**
```json
{
  "heatmap": "data:image/png;base64,iVBORw0KGgo...",
  "class_id": 29
}
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch, torchvision (EfficientNet-B2) |
| Explainability | pytorch-grad-cam (Grad-CAM) |
| Image Processing | OpenCV, Pillow |
| Backend API | Flask, Flask-CORS |
| Frontend | Vanilla HTML / CSS / JS (no framework) |
| Notebook | Jupyter, matplotlib, seaborn, scikit-learn |

---

## License

MIT
