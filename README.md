# NeuroVision: Deep Learning Image Classifier

A premium deep learning project using PyTorch for CIFAR-10 image classification, featuring a modern FastAPI-based web dashboard.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.8+
- (Optional) CUDA-enabled GPU for faster training

### 2. Environment Setup
```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Training the Model
To train the model from scratch and generate performance metrics:
```bash
python scripts/train.py
python scripts/evaluate.py
```
*Note: Pre-trained ResNet18 is used to ensure high performance even with short training times.*

### 4. Running the Web App
Launch the interactive dashboard to test your own images:
```bash
python app/main.py
```
Then open your browser at **http://localhost:8000**

## 📂 Project Structure
- `app/`: Web application source code (FastAPI + Vanilla JS/CSS).
- `scripts/`: Training and evaluation scripts.
- `models/`: Saved model weights (`.pth`).
- `reports/`: Training curves, confusion matrix, and classification report.
- `data/`: Dataset storage (created automatically).

## 🛠 Features
- **Transfer Learning**: ResNet18 architecture for robust feature extraction.
- **Data Augmentation**: Enhances model generalization via random crops and flips.
- **Glassmorphism UI**: High-end dashboard with real-time prediction bars.
- **Performance Analytics**: Visualized training curves and confusion matrix.
