import os
import numpy as np
from tensorflow import keras
from src.face_detector import FaceDetector
from PIL import Image

LABELS = ['angry','disgust','fear','happy','sad','surprise','neutral']

class EmotionPredictor:
    def __init__(self, model_path=None):
        self.detector = FaceDetector()
        # prefer a landmark-MLP model by default
        model_path = model_path or 'models/landmark_mlp.h5'
        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            self.is_dummy = False
        else:
            # create a tiny dummy model matching MediaPipe 468*3 inputs if needed
            from tensorflow.keras import layers, Model, Input
            inp = Input(shape=(468*3,))
            x = layers.Dense(128, activation='relu')(inp)
            x = layers.Dense(64, activation='relu')(x)
            out = layers.Dense(len(LABELS), activation='softmax')(x)
            self.model = Model(inputs=inp, outputs=out)
            self.is_dummy = True

    def predict_ndarray(self, rgb_image):
        """
        rgb_image: HxWx3 numpy uint8
        """
        det = self.detector.get_landmarks(rgb_image)
        if det is None:
            return {'top_label': None, 'top_conf': 0.0}
        vec = det['landmarks'].reshape(1, -1)
        # optional normalization: zero-mean
        vec = (vec - vec.mean(axis=1, keepdims=True)) / (vec.std(axis=1, keepdims=True)+1e-6)
        probs = self.model.predict(vec)[0]
        idx = int(np.argmax(probs))
        return {
            'top_label': LABELS[idx],
            'top_conf': float(probs[idx]),
            'probs': {l: float(p) for l,p in zip(LABELS, probs)},
            'box': det['box']
        }

    def predict_pil(self, pil_img):
        rgb = np.array(pil_img.convert('RGB'))
        return self.predict_ndarray(rgb)
