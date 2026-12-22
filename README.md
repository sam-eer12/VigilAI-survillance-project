# VigilAI - YOLOv11 Surveillance System

A comprehensive surveillance system using YOLOv11 for object detection with a Flask backend API, React/Vite web dashboard, and live camera feed capabilities.

## Features

- **YOLOv11 Training**: Train standard (HackByte) or combined multi-dataset YOLOv11 models
- **Live Detection**: Real-time object detection via webcam/camera feed with MJPEG streaming
- **Multi-Class Detection**:
  - Standard model: `FireExtinguisher`, `ToolBox`, `OxygenTank`
  - Combined model: `FireExtinguisher`, `ToolBox`, `OxygenTank`, `fire`, `smoke`, `other`, `violence`, `non-violence`
- **Web Dashboard**: Control training, live detection, screenshots, logs, and model evaluation from the browser
- **Model Evaluation**: Evaluation and training metrics dashboard backed by `results.csv` / `results.json`

## Project Structure

```text
VigilAI-survillance-project/
├── backend/
│   ├── __init__.py
│   ├── flask_api.py             # Flask REST & MJPEG streaming API server (port 5431)
│   ├── vigilai.py               # Core VigilAI detection, training & evaluation CLI
│   ├── train_combined_model.py  # Multi-dataset combined YOLOv11 trainer
│   └── requirements.txt         # Python dependencies
├── frontend/                    # React + Vite + TypeScript + shadcn-ui dashboard
│   ├── public/
│   ├── src/
│   └── package.json
├── scripts/
│   ├── run_combined_training.py # Helper script to run combined model training
│   └── test_csv.py              # Utility script to inspect training results.csv
├── models/
│   └── yolo11m.pt               # Pretrained YOLOv11m base weights
├── runs/
│   └── train/
│       └── vigilai_yolov11/     # Trained weights, plots, metrics, and results.csv
├── screenshots/                 # Captured detection screenshots
├── package.json                 # Root convenience scripts
├── requirements.txt             # Points to backend/requirements.txt
└── vercel.json                  # Vercel Python deployment config
```

## Requirements

- Python 3.8+
- Node.js 18+ and npm (for the web frontend)
- CUDA-capable GPU (recommended for training)
- Webcam/Camera for live detection

## Quick Setup

### 1. Backend Setup

```bash
# Install PyTorch (with CUDA if available)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install backend dependencies
pip install -r backend/requirements.txt
```

### 2. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

## Running the Application

### Start Backend API Server

```bash
npm run backend
# or directly:
python backend/flask_api.py
```

The Flask API runs on `http://localhost:5431`.

### Start Frontend Dashboard

```bash
npm run dev
# or directly:
cd frontend && npm run dev
```

The Vite dev server runs on `http://localhost:5173`. Set `VITE_API_BASE_URL` if your backend runs on a different URL.

## CLI Usage

### 1. Extract Dataset
```bash
python backend/vigilai.py --mode extract
```

### 2. Train YOLOv11 Model
```bash
# Standard HackByte dataset training
python backend/vigilai.py --mode train

# Custom training parameters
python backend/vigilai.py --mode train --epochs 100 --batch 32 --img-size 640

# Combined multi-dataset training
python backend/vigilai.py --mode train-combined --epochs 50 --batch 4 --img-size 640
# or:
python scripts/run_combined_training.py
```

### 3. Live Camera Detection
```bash
# Use latest trained model
python backend/vigilai.py --mode detect

# Use specific model
python backend/vigilai.py --mode detect --model runs/train/vigilai_yolov11/weights/best.pt

# Custom camera and confidence
python backend/vigilai.py --mode detect --camera 0 --conf 0.6
```

Controls:
- **Q** / **ESC**: Quit detection
- **S**: Save screenshot to `screenshots/`
- Click **STOP** button on the frame to quit

### 4. Evaluate Model
```bash
python backend/vigilai.py --mode evaluate --model runs/train/vigilai_yolov11/weights/best.pt
```

### 5. Inspect Training Metrics CSV
```bash
python scripts/test_csv.py
```

## Model Architecture

The system defaults to YOLOv11m (`models/yolo11m.pt`). Supported variants via `--model-size`:
- `n` (`yolo11n.pt`) - Nano (fastest)
- `s` (`yolo11s.pt`) - Small
- `m` (`yolo11m.pt`) - Medium
- `l` (`yolo11l.pt`) - Large
- `x` (`yolo11x.pt`) - Extra Large (most accurate)

## Dataset Structure

Place datasets in the repository root (they are gitignored):

```text
HackByte_Dataset/
├── data/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── classes.txt
└── yolo_params.yaml
```

For combined training, also place `FireSmokeNEWdataset.v1i.yolov9/` and `violence-detection-dataset/` in the repository root.

## Programmatic Usage

```python
import cv2
from backend.vigilai import VigilAI

vigilai = VigilAI()
vigilai.load_model('runs/train/vigilai_yolov11/weights/best.pt')

frame = cv2.imread('image.jpg')
annotated_frame, detections = vigilai.detect_objects(frame)

for det in detections:
    print(f"Found {det['class']} with confidence {det['confidence']:.2f}")
```

## Output Structure

```text
runs/
└── train/
    └── vigilai_yolov11/
        ├── weights/
        │   ├── best.pt      # Best model weights
        │   └── last.pt      # Last epoch weights
        ├── results.csv      # Epoch metrics
        ├── results.png      # Training curves
        ├── confusion_matrix.png
        └── val_batch0_labels.jpg
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
