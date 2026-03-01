import cv2
from datetime import datetime

from config import CAMERA_INDEX
from database import has_attendance_today, log_attendance, get_person
from face_models import FacePipeline
from index_manager import search_embedding


def main():
    pipeline = FacePipeline()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("[Attendance] Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = pipeline.detect_and_embed(frame)

            for f in faces:
                x1, y1, x2, y2 = f["bbox"]
                emb = f["embedding"]

                person_id, distance = search_embedding(emb)
                label = "Unknown"

                if person_id is not None:
                    # Fetch person record
                    person_row = get_person(person_id)
                    if person_row:
                        _, name, _ = person_row
                    else:
                        name = f"ID {person_id}"

                    # Log attendance once per day
                    if not has_attendance_today(person_id):
                        log_attendance(person_id)
                        print(
                            f"[Attendance] Marked present: {name} at {datetime.now().isoformat()}"
                        )

                    label = f"{name} ({distance:.2f})"
                else:
                    if distance is not None:
                        label = f"Unknown ({distance:.2f})"

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("Attendance", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

