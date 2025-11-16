import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh

class FaceDetector:
    def __init__(self, static_image_mode=False, max_faces=1, refine_landmarks=False):
        self.face_mesh = mp_face.FaceMesh(static_image_mode=static_image_mode,
                                          max_num_faces=max_faces,
                                          refine_landmarks=refine_landmarks)
    def get_landmarks(self, rgb_image):
        # rgb_image: HxWx3 uint8
        h, w, _ = rgb_image.shape
        res = self.face_mesh.process(rgb_image)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0]
        vec = []
        for p in lm.landmark:
            vec.extend([p.x, p.y, p.z])
        # also compute bounding box around landmarks (pixel coords)
        xs = [p.x for p in lm.landmark]
        ys = [p.y for p in lm.landmark]
        x1 = int(min(xs) * w); x2 = int(max(xs) * w)
        y1 = int(min(ys) * h); y2 = int(max(ys) * h)
        return {
            'landmarks': np.array(vec, dtype=float),
            'box': (x1, y1, x2, y2)
        }
