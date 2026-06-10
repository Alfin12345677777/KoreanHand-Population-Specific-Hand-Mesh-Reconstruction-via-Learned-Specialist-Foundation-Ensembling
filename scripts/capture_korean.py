"""
capture_korean.py
=================

Interactive webcam capture for the Korean hand test set.

Live MediaPipe overlay (so you can see if the landmarks lock on before snapping).
SPACE to capture, N to advance pose, A to advance angle, S to advance subject,
ESC/Q to quit.

Saves to data/korean_test/raw/{subject_id}_{pose}_{angle}.jpg
and a sidecar .json with the live-detected 21 landmarks.

Usage:
  my_venv/bin/python scripts/capture_korean.py --subject s01
  my_venv/bin/python scripts/capture_korean.py --subject s02 --camera 1
"""

import os, sys, json, argparse, time
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision as mp_vision

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'hand_landmarker.task')
OUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'korean_test', 'raw')

POSES = ['open', 'relaxed', 'grip', 'fist', 'pinch',
         'ok', 'thumbsup', 'point', 'L', 'writing']
ANGLES = ['top', '45', 'front']

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


def make_detector():
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def draw_landmarks(frame, landmarks_norm):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks_norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (60, 220, 60), 2)
    for i, (x, y) in enumerate(pts):
        cv2.circle(frame, (x, y), 4, (0, 0, 255) if i == 0 else (255, 0, 0), -1)


def hud(frame, subject, pose, angle, n_taken, status, fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f'subject={subject}  pose={pose}  angle={angle}  taken={n_taken}',
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f'{status}',
                (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (60, 220, 60) if 'OK' in status else (60, 200, 220), 2)
    cv2.putText(frame, 'SPACE=capture  N=next pose  A=next angle  S=next subject  ESC=quit',
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f'{fps:.0f} fps', (w - 90, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)


def next_subject(s):
    """s01 → s02, s09 → s10, etc."""
    n = int(s.lstrip('s')) + 1
    return f's{n:02d}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', default='s01', help='subject id, e.g. s01')
    ap.add_argument('--camera', type=int, default=0, help='cv2 camera index')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    detector = make_detector()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f'ERROR: cannot open camera {args.camera}')
        sys.exit(1)

    subject = args.subject
    pose_idx = 0
    angle_idx = 0
    n_taken = 0
    status = 'live'
    t_prev = time.time()
    fps = 0.0

    print(f'Saving to: {OUT_DIR}')
    print(f'Start subject: {subject}  pose: {POSES[pose_idx]}  angle: {ANGLES[angle_idx]}')

    while True:
        ok, frame = cap.read()
        if not ok:
            print('camera read failed'); break
        frame = cv2.flip(frame, 1)  # mirror for natural feel

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = detector.detect(mp_img)
        detected = bool(result.hand_landmarks)
        if detected:
            draw_landmarks(frame, result.hand_landmarks[0])

        # fps
        t_now = time.time()
        dt = t_now - t_prev
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        t_prev = t_now

        pose = POSES[pose_idx]
        angle = ANGLES[angle_idx]
        live_status = ('LIVE: hand OK' if detected else 'LIVE: no hand')
        hud(frame, subject, pose, angle, n_taken,
            f'{status}  |  {live_status}', fps)

        cv2.imshow('capture_korean — SPACE to save', frame)
        k = cv2.waitKey(1) & 0xFF

        if k in (27, ord('q')):
            break
        elif k == ord('n'):
            pose_idx = (pose_idx + 1) % len(POSES)
            angle_idx = 0
            status = f'-> pose {POSES[pose_idx]}'
        elif k == ord('a'):
            angle_idx = (angle_idx + 1) % len(ANGLES)
            status = f'-> angle {ANGLES[angle_idx]}'
        elif k == ord('s'):
            subject = next_subject(subject)
            pose_idx = 0
            angle_idx = 0
            status = f'-> subject {subject}'
        elif k == 32:  # SPACE
            if not detected:
                status = 'NO HAND — try again'
                continue
            # Save the RAW frame (without HUD/overlay)
            ok2, raw_frame = cap.read()
            if not ok2:
                status = 'capture failed'
                continue
            raw_frame = cv2.flip(raw_frame, 1)
            stem = f'{subject}_{pose}_{angle}'
            # Avoid clobbering: add _NN if exists
            n = 0
            while True:
                suffix = '' if n == 0 else f'_{n:02d}'
                jpg = os.path.join(OUT_DIR, f'{stem}{suffix}.jpg')
                if not os.path.exists(jpg):
                    break
                n += 1
            cv2.imwrite(jpg, raw_frame)
            # Sidecar JSON with detected landmarks (normalized 0-1 coords)
            side = {
                'subject': subject, 'pose': pose, 'angle': angle,
                'image': os.path.basename(jpg),
                'image_size': [raw_frame.shape[1], raw_frame.shape[0]],
                'landmarks_norm': [[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]],
                'handedness': str(result.handedness[0][0].category_name)
                              if result.handedness else 'unknown',
            }
            with open(jpg.replace('.jpg', '.json'), 'w') as f:
                json.dump(side, f, indent=2)
            n_taken += 1
            status = f'SAVED: {os.path.basename(jpg)}  (#{n_taken})'

    cap.release()
    cv2.destroyAllWindows()
    print(f'Done. Captured {n_taken} frames into {OUT_DIR}')


if __name__ == '__main__':
    main()
