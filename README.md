# Facial Recognition Attendance System

This project is a **real-time facial recognition attendance system** built with:

- **InsightFace** (RetinaFace + ArcFace) for face detection and embeddings
- **OpenCV** for webcam video capture and visualization
- **FAISS** for efficient nearest-neighbor search on embeddings
- **SQLite** for storing people and attendance records

## 1. Setup

### 1.1. Create and activate a virtual environment (recommended)

```bash
cd c:\facial_recognition
python -m venv .venv
.venv\Scripts\activate
```

### 1.2. Install dependencies

```bash
pip install -r requirements.txt
```

> On Windows, `faiss-cpu` and `insightface` may take a bit to install. Make sure you are using a recent Python (3.9–3.12).

## 2. Project Structure

- `config.py` – configuration (paths, thresholds, camera index, etc.)
- `database.py` – SQLite database helpers (people, attendance)
- `face_models.py` – InsightFace (RetinaFace + ArcFace) loading and face extraction
- `index_manager.py` – FAISS index build/load/search utilities
- `enroll_person.py` – CLI tool to enroll a new person using the webcam
- `run_attendance.py` – real-time attendance script using webcam + FAISS
- `data/`
  - `db.sqlite3` – SQLite database
  - `faces/` – captured face crops per person
  - `embeddings/` – `.npy` embedding arrays per person
  - `faiss_index.bin` – FAISS index file
  - `faiss_ids.npy` – mapping from FAISS row index → person ID

## 3. First Run – Initialize and Enroll

### 3.1. Initialize database (auto)

The database is created automatically the first time you run any script that imports `database.py`. No manual step is required.

### 3.2. Enroll a new person

Run:

```bash
python enroll_person.py --name "John Doe"
```

Workflow:

1. Opens the default webcam.
2. Continuously detects faces using **RetinaFace** (via InsightFace `FaceAnalysis`).
3. For each good detection, it:
   - Extracts an **ArcFace embedding**.
   - Saves the aligned face crop under `data/faces/<person_id>/`.
   - Collects embeddings and finally stores them under `data/embeddings/person_<id>.npy`.
4. The person is inserted into the SQLite database (`persons` table).
5. The global FAISS index is (re)built so this person is recognizable.

Close the enrollment window with the `q` key.

## 4. Run Real-Time Attendance

After enrolling at least one person, start attendance:

```bash
python run_attendance.py
```

Behavior:

- Opens webcam.
- For each frame:
  - Detects faces with **RetinaFace**.
  - Extracts **ArcFace** embeddings.
  - Searches nearest neighbor in FAISS.
  - If the best match distance is below a configured threshold:
    - Resolves the corresponding person.
    - Marks **attendance** in the `attendance` table (one record per person per day).
  - Overlays name and match distance (or "Unknown") on the video.

Press `q` to exit.

## 5. Configuration

Adjust settings in `config.py`:

- `DATA_DIR` – root for `data/`
- `FACE_DET_SIZE` – RetinaFace detection size
- `EMBEDDING_DIM` – ArcFace embedding dimension (default 512)
- `FAISS_DISTANCE_THRESHOLD` – max L2 distance to consider a match
- `CAMERA_INDEX` – which webcam to use (0 = default)

## 6. Android App (TFLite)

An **Android** version of the attendance system is in the `android/` folder. It uses:

- **RetinaFace** (TFLite) for face detection
- **ArcFace** (TFLite) for face recognition embeddings
- **CameraX** for real-time camera
- **Room (SQLite)** for persons and embeddings
- **L2 distance** for embedding matching

### Setup

1. **Download TFLite models** – see [android/MODEL_SETUP.md](android/MODEL_SETUP.md):
   - `retinaface.tflite` – from [MobileNet-RetinaFace-TFLite](https://github.com/pangkywara/mobilenet-retinaface-tflite)
   - `arcface.tflite` – from [mobilesec/arcface-tensorflowlite](https://github.com/mobilesec/arcface-tensorflowlite)

2. **Place models** in `android/app/src/main/assets/`:
   - `retinaface.tflite`
   - `arcface.tflite`

3. **Build** with Android Studio or Gradle:
   ```bash
   cd android && ./gradlew assembleDebug
   ```

### Usage

- **Attendance:** Open the app → camera shows live feed → recognized faces are logged once per day.
- **Enroll:** Tap **Enroll** → enter name → tap **Start Capture** → look at the camera to capture 5 samples.

## 7. Notes and Assumptions

- The system is designed for **single-camera, small-to-medium user counts** (tens to a few hundreds of people).
- Rebuilding the FAISS index on each enrollment is acceptable at this scale; for very large deployments you may want incremental index updates and more advanced FAISS index types (e.g. IVF, HNSW).
- This is a **reference implementation**; you can later add:
  - A GUI or web dashboard
  - Export/analytics of attendance
  - Multi-camera support
  - Hardware acceleration for InsightFace (GPU)

