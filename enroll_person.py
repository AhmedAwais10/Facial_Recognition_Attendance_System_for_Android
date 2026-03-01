import argparse
import os
from typing import List

import cv2
import numpy as np

from config import FACES_DIR, EMBEDDINGS_DIR
from database import add_person
from face_models import FacePipeline
from index_manager import build_faiss_index


def _capture_embeddings_for_person(
    name: str,
    num_samples: int = 20,
) -> int:
    person_id = add_person(name)

    person_face_dir = os.path.join(FACES_DIR, str(person_id))
    os.makedirs(person_face_dir, exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    pipeline = FacePipeline()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    collected_embeddings: List[np.ndarray] = []
    sample_index = 0

    print(f"[Enroll] Look at the camera, collecting {num_samples} samples for {name}.")
    print("Press 'q' to quit early.")

    try:
        while sample_index < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            faces = pipeline.detect_and_embed(frame)

            # Choose the largest face if multiple
            if faces:
                faces_sorted = sorted(
                    faces,
                    key=lambda f: (f["bbox"][2] - f["bbox"][0])
                    * (f["bbox"][3] - f["bbox"][1]),
                    reverse=True,
                )
                best = faces_sorted[0]
                x1, y1, x2, y2 = best["bbox"]
                emb = best["embedding"]

                collected_embeddings.append(emb)

                # Save face crop image for inspection
                face_crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
                face_filename = os.path.join(
                    person_face_dir, f"{person_id}_{sample_index:03d}.jpg"
                )
                cv2.imwrite(face_filename, face_crop)

                sample_index += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{name} sample {sample_index}/{num_samples}",
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Enroll Person", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not collected_embeddings:
        raise RuntimeError("No embeddings collected; enrollment failed.")

    emb_array = np.vstack(collected_embeddings).astype("float32")
    emb_path = os.path.join(EMBEDDINGS_DIR, f"person_{person_id}.npy")
    np.save(emb_path, emb_array)
    print(f"[Enroll] Saved {emb_array.shape[0]} embeddings to {emb_path}")

    return person_id


def main():
    parser = argparse.ArgumentParser(description="Enroll a new person via webcam.")
    parser.add_argument("--name", required=True, help="Full name of the person")
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of face samples to collect",
    )
    args = parser.parse_args()

    person_id = _capture_embeddings_for_person(args.name, num_samples=args.samples)
    print(f"[Enroll] Person '{args.name}' has ID={person_id}")

    # Rebuild FAISS index from all persons that have embeddings
    person_ids_with_embeddings = []
    for filename in os.listdir(EMBEDDINGS_DIR):
        if filename.startswith("person_") and filename.endswith(".npy"):
            pid_str = filename[len("person_") : -4]
            try:
                pid = int(pid_str)
            except ValueError:
                continue
            person_ids_with_embeddings.append(pid)

    build_faiss_index(person_ids_with_embeddings)
    print("[Enroll] Rebuilt FAISS index.")


if __name__ == "__main__":
    main()

