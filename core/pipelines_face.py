# pipelines_face.py
import cv2


def run_face_pipeline(frame, face_engine, emotion_engine, ui):
    people = face_engine.analyze(frame)
    H, W = frame.shape[:2]
    ui.answer = f"Faces: {len(people)} | Emotion: {'ON' if emotion_engine.available() else 'N/A'}"

    for p in people:
        x, y, w, h = p.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

        emo_txt = "emotion: N/A"
        face_crop = frame[y:y+h, x:x+w]
        if face_crop.size:
            er = emotion_engine.predict(face_crop)
            if er:
                emo_txt = f"emotion: {er.label} ({int(er.score*100)}%)"

        look_txt = "looking: yes" if p.looking else "looking: no"
        pose_txt = f"yaw {p.yaw:+.0f} pitch {p.pitch:+.0f} roll {p.roll:+.0f}"
        blink_txt = "blink" if p.blink else f"eye_open {int(p.eye_open*100)}%"

        cv2.putText(frame, f"Person {p.person_id}", (x, max(20, y - 38)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, pose_txt, (x, max(20, y - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{look_txt} | {blink_txt}", (x, min(H - 10, y + h + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, emo_txt, (x, min(H - 10, y + h + 36)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)