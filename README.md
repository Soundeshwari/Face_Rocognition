# Face Emotion Recognition - Project

## Overview
This project provides a complete starter codebase for a **Facial Emotion Recognition** system that:
- Detects faces and extracts landmarks using **MediaPipe**
- Runs an emotion classifier (optionally trained on FER2013 or a landmark-MLP)
- Provides a Streamlit web demo for webcam or image upload inference

The repository includes training scripts, inference code, and a Streamlit demo. Because pretrained
model files are large and not bundled here, the demo will run with a small randomly-initialized
model until you train or provide a trained model.

## Contents
- `app_streamlit.py` - Streamlit demo (webcam + image upload)
- `requirements.txt` - Python dependencies
- `model/train_fer2013.py` - Training script (Keras) for FER2013 (image-based)
- `model/train_landmark_mlp.py` - Train MLP on MediaPipe landmarks
- `src/face_detector.py` - MediaPipe wrapper (face mesh/landmarks)
- `src/inference.py` - Inference helpers to load model and predict
- `scripts/download_data.sh` - helper script showing how to download FER2013 via Kaggle CLI
- `assets/` - sample mapping (emoji labels)
- `LICENSE` - MIT

## Quick setup (Linux / macOS / WSL)
1. Create and activate a virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. (Optional) Download FER2013 dataset using Kaggle and prepare it:
   - Install kaggle CLI and set up API token (kaggle.json)
   - Run: `bash scripts/download_data.sh`
4. Train a model (optional):
   - Image-based (FER2013): `python model/train_fer2013.py --data_csv path/to/fer2013.csv --epochs 30`
   - Landmark MLP: `python model/train_landmark_mlp.py --epochs 50`
5. Run the Streamlit demo:
   ```bash
   streamlit run app_streamlit.py
   ```

## Notes
- The demo will look for a model file at `models/landmark_mlp.h5` or `models/cnn_emotion.h5`.
- If no model is found, the app uses a tiny placeholder model so you can test the pipeline.
- Be mindful of privacy and consent when using facial recognition tools.

## License
MIT
