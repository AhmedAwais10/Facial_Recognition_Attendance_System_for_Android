from typing import List, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from config import INSIGHTFACE_MODEL_NAME, CTX_ID, FACE_DET_SIZE, FRAME_RESIZE_WIDTH


class FacePipeline:
    """Wraps InsightFace FaceAnalysis for detection + embedding."""

    def __init__(self):
        self.app = FaceAnalysis(name=INSIGHTFACE_MODEL_NAME)
        self.app.prepare(ctx_id=CTX_ID, det_size=FACE_DET_SIZE)

    def _prepare_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Optionally resize for speed; return resized frame and scale factor."""
        h, w = frame.shape[:2]
        if FRAME_RESIZE_WIDTH and w > FRAME_RESIZE_WIDTH:
            scale = FRAME_RESIZE_WIDTH / float(w)
            resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
            return resized, scale
        return frame, 1.0

    def detect_and_embed(self, frame: np.ndarray) -> List[dict]:
        """
        Detect faces and compute embeddings on a BGR frame.

        Returns a list of dicts:
        {
            "bbox": [x1, y1, x2, y2],
            "kps": keypoints,
            "embedding": np.ndarray (EMBEDDING_DIM,),
        }
        """
        resized, scale = self._prepare_frame(frame)
        # InsightFace expects RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        faces = self.app.get(rgb)

        results = []
        for f in faces:
            bbox = f.bbox.astype(int)
            if scale != 1.0:
                bbox = (bbox / scale).astype(int)
            embedding = f.normed_embedding  # already L2-normalized
            results.append(
                {
                    "bbox": bbox.tolist(),
                    "kps": f.kps,
                    "embedding": np.asarray(embedding, dtype=np.float32),
                }
            )
        return results

