"""
Focus Tracker - uses your webcam to estimate how long you actually studied.

How it decides "focused" each second:
  - Your face must be in front of the camera (not away from the desk)
  - Your head must not be turned far sideways (looking at books/screen is fine,
    looking down at notes is fine, turning away is not)
  - Your eyes must be open (long eye closure = drowsy, counted as not focused)
The first ~3 seconds calibrate to YOUR normal study posture (press C to redo).
Short glances away (under GRACE_SECONDS) are forgiven so you aren't penalised
for a quick look around.

Usage:
  python focus_tracker.py            # start tracking with the live dashboard (Q quit, P pause)
  python focus_tracker.py --report   # show today's summary without starting the camera
  python focus_tracker.py --report 2026-11-20   # summary for a specific day
  python focus_tracker.py --no-window           # track without the preview window (Ctrl+C to stop)

Logs are saved to focus_logs/YYYY-MM-DD.csv next to this script, so several
sessions in one day all add up to the end-of-day total.
"""

import argparse
import csv
import datetime as dt
import os
import sys
import time

import cv2
import numpy as np
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ---------- tweak these if detection feels too strict or too loose ----------
YAW_LIMIT_DEG = 30        # turning head left/right more than this = distracted
PITCH_UP_LIMIT_DEG = 25   # looking up (ceiling) more than this = distracted
PITCH_DOWN_LIMIT_DEG = 60 # looking down at books is fine up to this
EAR_CLOSED = 0.18         # eye aspect ratio below this = eyes closed
CLOSED_EYES_SECONDS = 3   # eyes closed longer than this = drowsy
GRACE_SECONDS = 5         # brief look-aways shorter than this still count as focus
CAMERA_INDEX = 0
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "focus_logs")
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def load_landmarker():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face model (one time, ~4 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
    return vision.FaceLandmarker.create_from_options(opts)

# MediaPipe face-mesh landmark ids
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
POSE_IDS = [1, 152, 33, 263, 61, 291]  # nose tip, chin, eye corners, mouth corners
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),        # nose tip
    (0.0, -63.6, -12.5),    # chin
    (-43.3, 32.7, -26.0),   # left eye outer corner
    (43.3, 32.7, -26.0),    # right eye outer corner
    (-28.9, -28.9, -24.1),  # left mouth corner
    (28.9, -28.9, -24.1),   # right mouth corner
], dtype=np.float64)


def eye_aspect_ratio(pts):
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    return (a + b) / (2.0 * c + 1e-6)


def head_pose(landmarks, w, h):
    img_pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in POSE_IDS], dtype=np.float64)
    focal = w
    cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, img_pts, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw = angles[0], angles[1]
    # normalise pitch into -90..90
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return pitch, yaw


def fmt(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def log_path(day):
    os.makedirs(LOG_DIR, exist_ok=True)
    return os.path.join(LOG_DIR, f"{day}.csv")


def report(day):
    path = log_path(day)
    if not os.path.exists(path):
        print(f"No focus log for {day}.")
        return
    totals = {"focused": 0.0, "distracted": 0.0, "away": 0.0, "drowsy": 0.0}
    hourly = {}
    first = last = None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            secs = float(row["seconds"])
            state = row["state"]
            totals[state] = totals.get(state, 0.0) + secs
            t = row["time"]
            first = first or t
            last = t
            hr = t[:2]
            hourly.setdefault(hr, 0.0)
            if state == "focused":
                hourly[hr] += secs
    tracked = sum(totals.values())
    pct = 100 * totals["focused"] / tracked if tracked else 0
    print(f"\n===== Focus report for {day} =====")
    print(f"Tracked from {first} to {last}")
    print(f"Total time at the camera : {fmt(tracked)}")
    print(f"Actually focused         : {fmt(totals['focused'])}  ({pct:.0f}%)")
    print(f"Distracted (looking away): {fmt(totals['distracted'])}")
    print(f"Drowsy (eyes closed)     : {fmt(totals['drowsy'])}")
    print(f"Away from desk           : {fmt(totals['away'])}")
    print("\nFocused minutes by hour:")
    for hr in sorted(hourly):
        mins = hourly[hr] / 60
        print(f"  {hr}:00  {'#' * int(mins // 2):<30} {mins:.0f} min")
    print()


STATE_COLORS = {"focused": (80, 200, 80), "distracted": (0, 165, 255),
                "drowsy": (60, 60, 230), "away": (130, 130, 130), "paused": (200, 160, 60),
                "calibrating": (200, 120, 200)}
PANEL_W = 380


def today_focus_so_far(day):
    path = log_path(day)
    total = 0.0
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["state"] == "focused":
                    total += float(row["seconds"])
    return total


def draw_overlay(frame, lm, w, h, pitch, yaw, state):
    """Draw what the tracker sees: face box, eye outlines, gaze/head arrow."""
    color = STATE_COLORS[state]
    xs = [p.x * w for p in lm]
    ys = [p.y * h for p in lm]
    x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for ids in (LEFT_EYE, RIGHT_EYE):
        pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in ids], np.int32)
        cv2.polylines(frame, [pts], True, (255, 255, 0), 1)
    for i in (468, 473):  # iris centres
        if i < len(lm):
            cv2.circle(frame, (int(lm[i].x * w), int(lm[i].y * h)), 3, (0, 255, 255), -1)
    nose = (int(lm[1].x * w), int(lm[1].y * h))
    tip = (int(nose[0] + yaw * 3), int(nose[1] - pitch * 3))
    cv2.arrowedLine(frame, nose, tip, color, 3, tipLength=0.3)


def gauge(panel, y, label, value, lo, hi, ok_lo, ok_hi):
    x0, x1 = 20, PANEL_W - 20
    cv2.putText(panel, f"{label}: {value:+.0f}" if label != "Eyes (EAR)" else f"{label}: {value:.2f}",
                (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    y += 8
    cv2.rectangle(panel, (x0, y), (x1, y + 10), (60, 60, 60), -1)
    sx = lambda v: int(x0 + (np.clip(v, lo, hi) - lo) / (hi - lo) * (x1 - x0))
    cv2.rectangle(panel, (sx(ok_lo), y), (sx(ok_hi), y + 10), (50, 110, 50), -1)
    cv2.circle(panel, (sx(value), y + 5), 7, (255, 255, 255), -1)


metrics_ear_closed = [EAR_CLOSED]


def build_dashboard(frame, state, session_focus, session_total, today_focus, timeline, metrics):
    h = frame.shape[0]
    panel = np.full((h, PANEL_W, 3), 30, np.uint8)
    color = STATE_COLORS[state]
    cv2.rectangle(panel, (0, 0), (PANEL_W, 70), color, -1)
    cv2.putText(panel, state.upper(), (20, 48), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2)

    def big(y, label, text, scale=1.4):
        cv2.putText(panel, label, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
        cv2.putText(panel, text, (20, y + 42), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2)

    big(100, "FOCUSED TODAY", fmt(today_focus))
    big(170, "THIS SESSION", fmt(session_focus), 1.0)
    pct = 100 * session_focus / session_total if session_total else 0
    cv2.putText(panel, f"{pct:.0f}% of {fmt(session_total)} at desk", (20, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # timeline of the last few minutes, one column per second
    y = 260
    cv2.putText(panel, "LAST 5 MINUTES", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
    bar_w = PANEL_W - 40
    recent = timeline[-300:]
    for i, s in enumerate(recent):
        x = 20 + int(i * bar_w / 300)
        cv2.rectangle(panel, (x, y + 10), (x + max(1, bar_w // 300), y + 35), STATE_COLORS[s], -1)

    if state == "calibrating":
        cv2.putText(panel, "Calibrating: sit the way you normally", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 200, 230), 1)
        cv2.putText(panel, "study and look at your book/screen", (20, 362), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 200, 230), 1)
    elif metrics:
        pitch, yaw, ear = metrics
        gauge(panel, 330, "Head turn (yaw)", yaw, -60, 60, -YAW_LIMIT_DEG, YAW_LIMIT_DEG)
        gauge(panel, 375, "Head tilt (pitch)", pitch, -70, 40, -PITCH_DOWN_LIMIT_DEG, PITCH_UP_LIMIT_DEG)
        gauge(panel, 420, "Eyes (EAR)", ear, 0.05, 0.4, metrics_ear_closed[0], 0.4)
    else:
        cv2.putText(panel, "No face detected", (20, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (130, 130, 130), 1)

    cv2.putText(panel, "Q quit   P pause   C recalibrate", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return np.hstack([frame, panel])


def track(show_window):
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit("Could not open the camera. Close other apps using it, or change CAMERA_INDEX.")

    landmarker = load_landmarker()
    t0 = time.time()
    day = dt.date.today().isoformat()
    path = log_path(day)
    new_file = not os.path.exists(path)
    logf = open(path, "a", newline="")
    writer = csv.writer(logf)
    if new_file:
        writer.writerow(["time", "state", "seconds"])

    session_focus = 0.0
    last_tick = time.time()
    last_good = time.time()
    eyes_closed_since = None
    bucket_state, bucket_secs = None, 0.0
    today_prev = today_focus_so_far(day)
    session_total = 0.0
    timeline, tl_acc = [], 0.0
    paused = False
    calib, base = [], None  # baseline pitch/yaw/EAR for YOUR normal study posture
    print("Tracking... press Q in the camera window (or Ctrl+C) to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            now = time.time()
            dt_s = min(now - last_tick, 2.0)
            last_tick = now
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if h > 540:  # keep the window a sensible size
                frame = cv2.resize(frame, (int(w * 540 / h), 540))
                h, w = frame.shape[:2]
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            res = landmarker.detect_for_video(mp_img, int((now - t0) * 1000))
            faces = res.face_landmarks

            raw = "away"
            info = "No face"
            metrics = None
            if faces:
                lm = faces[0]
                pitch, yaw = head_pose(lm, w, h)
                pts = lambda ids: np.array([(lm[i].x * w, lm[i].y * h) for i in ids])
                ear = (eye_aspect_ratio(pts(LEFT_EYE)) + eye_aspect_ratio(pts(RIGHT_EYE))) / 2
                if base is None:
                    calib.append((pitch, yaw, ear))
                    if len(calib) >= 60:  # ~2-3 seconds of frames
                        base = np.median(np.array(calib), axis=0)
                pitch -= base[0] if base is not None else pitch
                yaw -= base[1] if base is not None else yaw
                ear_closed = max(0.10, 0.65 * base[2]) if base is not None else EAR_CLOSED
                metrics_ear_closed[0] = ear_closed
                if ear < ear_closed:
                    eyes_closed_since = eyes_closed_since or now
                else:
                    eyes_closed_since = None
                if eyes_closed_since and now - eyes_closed_since > CLOSED_EYES_SECONDS:
                    raw = "drowsy"
                elif abs(yaw) > YAW_LIMIT_DEG or pitch > PITCH_UP_LIMIT_DEG or pitch < -PITCH_DOWN_LIMIT_DEG:
                    raw = "distracted"
                else:
                    raw = "focused"
                info = f"yaw {yaw:+.0f}  pitch {pitch:+.0f}  EAR {ear:.2f}"
                metrics = (pitch, yaw, ear)

            if base is None:
                raw = "calibrating"
            if raw in ("focused", "calibrating"):
                last_good = now
                state = "focused"
            elif now - last_good < GRACE_SECONDS:
                state = "focused"  # brief glance, forgiven
            else:
                state = raw
            if raw == "calibrating":
                state = "calibrating"

            if paused:
                state = "paused"
            else:
                session_total += dt_s
                if state in ("focused", "calibrating"):
                    session_focus += dt_s
            tl_acc += dt_s
            while tl_acc >= 1.0:
                timeline.append(state)
                tl_acc -= 1.0
            timeline = timeline[-300:]

            # write one row per ~10s of the same state to keep the log small
            log_state = "focused" if state == "calibrating" else state
            if log_state != bucket_state or bucket_secs >= 10:
                if bucket_state and bucket_state != "paused" and bucket_secs > 0:
                    writer.writerow([dt.datetime.now().strftime("%H:%M:%S"), bucket_state, f"{bucket_secs:.1f}"])
                    logf.flush()
                bucket_state, bucket_secs = log_state, 0.0
            bucket_secs += dt_s

            if show_window:
                if faces:
                    draw_overlay(frame, faces[0], w, h,
                                 metrics[0], metrics[1], state)
                dash = build_dashboard(frame, state, session_focus, session_total,
                                       today_prev + session_focus, timeline, metrics)
                cv2.imshow("Focus Tracker", dash)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("p"), ord("P")):
                    paused = not paused
                if key in (ord("c"), ord("C")):
                    calib, base = [], None
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if bucket_state and bucket_state != "paused" and bucket_secs > 0:
            writer.writerow([dt.datetime.now().strftime("%H:%M:%S"), bucket_state, f"{bucket_secs:.1f}"])
        logf.close()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print(f"\nThis session you focused for {fmt(session_focus)}.")
        report(day)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Webcam focus tracker")
    ap.add_argument("--report", nargs="?", const=dt.date.today().isoformat(), metavar="YYYY-MM-DD",
                    help="print the summary for a day (default today) and exit")
    ap.add_argument("--no-window", action="store_true", help="run without the preview window")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    else:
        track(show_window=not args.no_window)
