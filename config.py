import os
from datetime import time


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
DB_PATH = os.path.join(DATA_DIR, "db.sqlite3")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
FAISS_IDS_PATH = os.path.join(DATA_DIR, "faiss_ids.npy")

# Ensure base directories exist early
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# Camera / video
CAMERA_INDEX = 0  # default webcam
FRAME_RESIZE_WIDTH = 640  # optionally resize frames for speed

# InsightFace / ArcFace
INSIGHTFACE_MODEL_NAME = "buffalo_l"  # includes RetinaFace + ArcFace
CTX_ID = -1  # -1 = CPU, >=0 = GPU device index
FACE_DET_SIZE = (640, 640)

# Embeddings
EMBEDDING_DIM = 512  # ArcFace embedding dimension

# FAISS
FAISS_DISTANCE_THRESHOLD = 1.1  # tune based on your data
FAISS_K = 1  # nearest neighbor

# Attendance logic
ATTENDANCE_ONCE_PER_DAY = True
ATTENDANCE_DAY_CHANGE_TIME = time(0, 0, 0)  # midnight; can shift "day" start if needed

