"""
J.A.R.V.I.S. FOCUS MONITOR  -  webcam focus tracker for CA Final study

What it does
  * Watches you through the webcam (MediaPipe FaceLandmarker) and decides every
    second whether you are FOCUSED, DISTRACTED, DROWSY or AWAY.
  * Looking down at books and writing notes is NORMAL studying and is never flagged.
    Only turning far sideways, looking up/away, leaving the desk, or really dozing
    off raises the flashing red WARNING (+ beep).
  * Study panel: pick what you are studying (paper -> chapter) and tick items done.
  * Syllabus dashboard: every CA Final paper/chapter, status, deadlines, progress.
  * FocusLog.xlsx (next to this script) is rebuilt automatically from all logs.

Usage
  python focus_tracker.py                  # open the JARVIS window
  python focus_tracker.py --mute           # start with the beep switched off
  python focus_tracker.py --report         # text summary for today (no camera)
  python focus_tracker.py --report 2026-11-20
  python focus_tracker.py --excel          # rebuild FocusLog.xlsx now (no camera)
  python focus_tracker.py --no-window      # track without the window (Ctrl+C to stop)

Keys (window must be focused, and you must not be typing in a text box):
  C recalibrate   P pause/resume   B beep on/off   Q quit
"""

import argparse
import csv
import datetime as dt
import json
import random
import re
import math
import os
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from types import SimpleNamespace

import cv2
import numpy as np

try:  # beep (Windows only; everything else still works elsewhere)
    import winsound
except ImportError:  # pragma: no cover
    winsound = None

USER_NAME = "Jaga"          # used in the spoken/on-screen roasts, praise and verdicts (also: --name)

# ---------- tweak these if detection feels too strict or too loose ----------
YAW_LIMIT_DEG = 25          # head yaw + eye-gaze yaw beyond this = looking away (see SENSITIVITY below)
PITCH_UP_LIMIT_DEG = 15     # looking up (head + eyes) more than this above your baseline = distracted
PITCH_DOWN_LIMIT_DEG = 68   # looking down at books is fine all the way to this angle below your baseline
HEAD_DOWN_DEG = 12          # head pitched down more than this = "reading/writing" posture
EAR_CLOSED_FACTOR = 0.65    # eyes "closed" when EAR < this x your calibrated open-eye EAR
CLOSED_LEVEL_SECONDS = 4    # head level + eyes closed this long = drowsy
DROOP_PITCH_DEG = 35        # head drooping at least this far down ...
CLOSED_DROOP_SECONDS = 12   # ... AND eyes closed this long = drowsy (reading down looks like closed eyes)
DOWN_EAR_STRICT = 0.7      # with head down, eyes must be this much more closed than normal to count
GRACE_SECONDS = 3           # sideways / upward look-aways shorter than this still count as focus
AWAY_GRACE_DOWN_SECONDS = 20  # face lost while head was bent over a book: forgive this long
BEEP_INTERVAL_SECONDS = 3   # warning beep repeats this often while distracted
EXCEL_REFRESH_SECONDS = 300 # rebuild FocusLog.xlsx every 5 minutes while running
GAZE_DEG_PER_RATIO = 110    # how many degrees of eye rotation one unit of iris-ratio shift is worth
GAZE_V_DEG_PER_UNIT = 90    # same for the vertical iris offset
HEAD_YAW_ALONE_FACTOR = 1.4 # head turned this x the limit counts even if the eyes point back at the screen
CALIB_MAX_YAW = 25          # calibration is rejected if you were already turned this far from the camera
CALIB_MAX_PITCH = 40
EMA_TAU_SECONDS = 0.15      # smoothing of pitch/yaw/gaze (responsive but not jittery)
SENSITIVITY = {             # Low / Normal / Strict presets  (yaw limit, pitch-up limit, grace seconds)
    "Low": {"yaw": 35, "up": 25, "grace": 5},
    "Normal": {"yaw": 25, "up": 15, "grace": 3},
    "Strict": {"yaw": 18, "up": 10, "grace": 2},
}
DEFAULT_SENSITIVITY = "Normal"
CAMERA_INDEX = 0
VIDEO_MAX_H = 480           # camera preview height inside the window
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

PAPER_SUBJECT_ORDER = []  # filled from the syllabus




def log_dir():
    return os.path.join(BASE_DIR, "focus_logs")


# ---------- crash / error log: focus_logs/error_log.txt (full tracebacks, never crashes the app itself) ----------
ERROR_LOG_MAX_BYTES = 1_000_000
_err_seen = {}
_err_lock = threading.Lock()
_fault_file = None


def error_log_path():
    return os.path.join(log_dir(), "error_log.txt")


def log_error(where, exc_info=None, note=""):
    """Append a full traceback to focus_logs/error_log.txt. Repeats of the same error are throttled
    (first 3, then every 200th) so a per-frame error cannot fill the disk. Returns True if written."""
    import traceback
    try:
        if exc_info is None:
            exc_info = sys.exc_info()
        et, ev, tb = exc_info
        text = "".join(traceback.format_exception(et, ev, tb)) if et is not None else (note or "(no exception)")
        sig = (where, et.__name__ if et else "", str(ev)[:120])
        with _err_lock:
            n = _err_seen[sig] = _err_seen.get(sig, 0) + 1
            if n > 3 and n % 200 != 0:
                return False
            os.makedirs(log_dir(), exist_ok=True)
            path = error_log_path()
            try:
                if os.path.getsize(path) > ERROR_LOG_MAX_BYTES:
                    os.replace(path, path + ".old")
            except OSError:
                pass
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"==== {dt.datetime.now():%Y-%m-%d %H:%M:%S}  [{where}]  (x{n}) {note}\n{text}\n")
        return True
    except Exception:
        return False


def install_crash_logging(root=None):
    """Route uncaught exceptions (main thread, worker threads, Tk callbacks) and hard crashes to the error log."""
    global _fault_file

    def hook(et, ev, tb):
        log_error("uncaught", (et, ev, tb))
        sys.__excepthook__(et, ev, tb)

    sys.excepthook = hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = lambda a: log_error(f"thread {getattr(a.thread, 'name', '?')}", (a.exc_type, a.exc_value, a.exc_traceback))
    if root is not None:
        root.report_callback_exception = lambda et, ev, tb: log_error("tk callback", (et, ev, tb))
    try:
        import faulthandler
        if _fault_file is None:
            os.makedirs(log_dir(), exist_ok=True)
            _fault_file = open(os.path.join(log_dir(), "fault_log.txt"), "a")
            faulthandler.enable(_fault_file)      # native crashes (camera driver, mediapipe) leave a stack here
    except Exception:
        pass


def clamp_window(w, h, x, y, sw, sh, min_w=1180, min_h=780):
    """Keep a remembered window size/position on-screen (monitor unplugged / resolution changed)."""
    w = int(max(min(min_w, sw), min(w, sw)))
    h = int(max(min(min_h, sh), min(h, sh - 40)))
    x = int(max(0, min(x, sw - min(w, 200))))
    y = int(max(0, min(y, sh - 120)))
    x = min(x, max(0, sw - w)) if w <= sw else 0
    y = min(y, max(0, sh - h - 40)) if h + 40 <= sh else 0
    return w, h, x, y


def today_str():
    return dt.date.today().isoformat()


def fmt(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def load_landmarker():
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100_000:
        print("Downloading face model (one time, ~4 MB)...")
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as r, open(MODEL_PATH + ".part", "wb") as out:
                out.write(r.read())
            os.replace(MODEL_PATH + ".part", MODEL_PATH)
        except Exception as e:
            log_error("face model download")
            sys.exit(f"The face model (face_landmarker.task) is missing and could not be downloaded ({e}).\n"
                     f"Connect to the internet once and start again, or download it from:\n{MODEL_URL}\n"
                     f"and save it next to this script.")
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
    return vision.FaceLandmarker.create_from_options(opts)


def detect_faces(landmarker, frame_bgr, ts_ms):
    import mediapipe as mp
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                      data=np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
    return landmarker.detect_for_video(mp_img, int(ts_ms)).face_landmarks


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
    """(pitch, yaw) in degrees from the face's forward vector. pitch > 0 = chin UP (looking up), pitch < 0 =
    looking DOWN (books). yaw is signed (sign only matters relative to the calibrated baseline); |yaw| is how far the
    head is turned from facing the camera. Using the forward vector avoids Euler-angle wrap-around."""
    img_pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in POSE_IDS], dtype=np.float64)
    focal = w
    cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, img_pts, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    f = rmat @ np.array([0.0, 0.0, 1.0])     # nose direction in camera coords (x right, y down, z away)
    yaw = math.degrees(math.atan2(f[0], -f[2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -f[1]))))
    return pitch, yaw


def gaze_ratio(lm, w, h):
    """Iris position inside each eye, averaged: (gx, gy). gx 0..1 across the eye in image-x (0.5 = centred),
    gy = vertical iris offset / eye width (+ = iris lower in the eye). Roll-robust (measured along the eye axis)."""
    gxs, gys = [], []
    for c0, c1, iris in ((33, 133, 468), (362, 263, 473)):
        if iris >= len(lm):
            return None
        p0 = np.array([lm[c0].x * w, lm[c0].y * h])
        p1 = np.array([lm[c1].x * w, lm[c1].y * h])
        pi = np.array([lm[iris].x * w, lm[iris].y * h])
        if p1[0] < p0[0]:
            p0, p1 = p1, p0
        axis = p1 - p0
        width = np.linalg.norm(axis) + 1e-6
        u = axis / width
        v = np.array([-u[1], u[0]])            # perpendicular, pointing image-down for an upright eye
        mid = (p0 + p1) / 2
        d = pi - mid
        gxs.append(float(np.dot(d, u) / width + 0.5))
        gys.append(float(np.dot(d, v) / width))
    return float(np.mean(gxs)), float(np.mean(gys))


def measure(lm, w, h):
    """Raw (pitch, yaw, ear, gaze_x, gaze_y) for one detected face. pitch > 0 = looking up, < 0 = looking down."""
    pitch, yaw = head_pose(lm, w, h)
    pts = lambda ids: np.array([(lm[i].x * w, lm[i].y * h) for i in ids])
    ear = (eye_aspect_ratio(pts(LEFT_EYE)) + eye_aspect_ratio(pts(RIGHT_EYE))) / 2
    g = gaze_ratio(lm, w, h) or (0.5, 0.0)
    return float(pitch), float(yaw), float(ear), g[0], g[1]
# ======================================================================
#  SYLLABUS DATA  (ICAI new scheme, May 2027 attempt)
#  Written to syllabus.json next to this script if that file is missing.
#  You can edit syllabus.json freely (add/rename/remove items). Progress and
#  deadlines are stored separately in syllabus_progress.json, keyed by item id.
# ======================================================================
SRC_ICAI_FINAL = "https://boslive.icai.org/study_material_new_paper_details.php?c=final&language=English"
SRC_MIRROR = "https://www.vsijaipur.com/ca-final-study-material/"

FR_CHAPTERS = [
    ("Introduction to Indian Accounting Standards", []),
    ("Conceptual Framework for Financial Reporting under Ind AS", []),
    ("Ind AS on Presentation of Items in the Financial Statements", ["Ind AS 1", "Ind AS 34", "Ind AS 7"]),
    ("Ind AS on Measurement based on Accounting Policies", ["Ind AS 8", "Ind AS 10", "Ind AS 113"]),
    ("Ind AS 115 Revenue from Contracts with Customers", []),
    ("Ind AS on Assets of the Financial Statements", ["Ind AS 2", "Ind AS 16", "Ind AS 23", "Ind AS 36", "Ind AS 38", "Ind AS 40", "Ind AS 105", "Ind AS 116"]),
    ("Other Indian Accounting Standards", ["Ind AS 41", "Ind AS 20", "Ind AS 102"]),
    ("Ind AS on Liabilities of the Financial Statements", ["Ind AS 19", "Ind AS 37"]),
    ("Ind AS on Items impacting the Financial Statements", ["Ind AS 12", "Ind AS 21"]),
    ("Ind AS on Disclosures in the Financial Statements", ["Ind AS 24", "Ind AS 33", "Ind AS 108"]),
    ("Accounting and Reporting of Financial Instruments", ["Scope and Definitions", "Classification and Measurement", "Equity and Financial Liabilities", "Derivatives and Embedded Derivatives", "Recognition and Derecognition", "Hedge Accounting", "Disclosures"]),
    ("Ind AS 103 Business Combinations", []),
    ("Consolidated and Separate Financial Statements of Group Entities", []),
    ("Ind AS 101 First-time Adoption of Indian Accounting Standards", []),
    ("Analysis of Financial Statements", []),
    ("Professional and Ethical Duty of a Chartered Accountant", []),
    ("Accounting and Technology", []),
]
AFM_CHAPTERS = ["Financial Policy and Corporate Strategy", "Risk Management", "Advanced Capital Budgeting Decisions",
    "Security Analysis", "Security Valuation", "Portfolio Management", "Securitization", "Mutual Funds",
    "Derivatives Analysis and Valuation", "Foreign Exchange Exposure and Risk Management",
    "International Financial Management", "Interest Rate Risk Management", "Business Valuation",
    "Mergers, Acquisitions and Corporate Restructuring", "Startup Finance"]
AUDIT_CHAPTERS = ["Quality Control", "General Auditing Principles and Auditors' Responsibilities",
    "Audit Planning, Strategy and Execution", "Materiality, Risk Assessment and Internal Control", "Audit Evidence",
    "Completion and Review", "Reporting", "Specialised Areas", "Audit-related Services", "Review of Financial Information",
    "Prospective Financial Information and Other Assurance Services", "Digital Auditing & Assurance", "Group Audits",
    "Special Features of Audit of Banks & Non-Banking Financial Companies", "Overview of Audit of Public Sector Undertakings",
    "Internal Audit", "Due Diligence, Investigation & Forensic Audit",
    "Emerging Areas: Sustainable Development Goals (SDG) & Environment, Social and Governance (ESG) Assurance",
    "Professional Ethics & Liabilities of Auditors"]
DT_CHAPTERS = ["Basic Concepts", "Incomes which do not form part of Total Income", "Profits and Gains of Business or Profession",
    "Capital Gains", "Income from Other Sources", "Income of Other Persons included in Assessee's Total Income",
    "Aggregation of Income, Set Off or Carry Forward of Losses", "Deductions from Gross Total Income",
    "Assessment of Various Entities", "Assessment of Trusts and Institutions, Political Parties and Other Special Entities",
    "Tax Planning, Tax Avoidance and Tax Evasion", "Taxation of Digital Transactions", "Deduction, Collection and Recovery of Tax",
    "Income Tax Authorities", "Assessment Procedure", "Appeals and Revision", "Dispute Resolution", "Miscellaneous Provisions",
    "Provisions to Counteract Unethical Tax Practices", "Tax Audit and Ethical Compliances", "Non Resident Taxation",
    "Double Taxation Relief", "Advance Rulings", "Transfer Pricing", "Fundamentals of BEPS",
    "Application and Interpretation of Tax Treaties", "Overview of Model Tax Conventions",
    "Latest Developments in International Taxation"]
IDT_CHAPTERS = ["GST: Supply under GST", "GST: Charge of GST", "GST: Place of Supply", "GST: Exemptions from GST", "GST: Time of Supply",
    "GST: Value of Supply", "GST: Input Tax Credit", "GST: Registration", "GST: Tax Invoice, Credit and Debit Notes",
    "GST: Accounts and Records; E-way Bill", "GST: Payment of Tax", "GST: Electronic Commerce Transactions under GST",
    "GST: Returns", "GST: Import and Export under GST", "GST: Refunds", "GST: Job Work", "GST: Assessment and Audit",
    "GST: Inspection, Search, Seizure and Arrest", "GST: Demand and Recovery", "GST: Liability to Pay in Certain Cases",
    "GST: Offences and Penalties and Ethical Aspects under GST", "GST: Appeals and Revisions", "GST: Advance Ruling",
    "GST: Miscellaneous Provisions",
    "Customs: Levy of and Exemptions from Customs Duty", "Customs: Types of Duty", "Customs: Classification of Imported & Exported Goods",
    "Customs: Valuation under the Customs Act, 1962", "Customs: Importation and Exportation of Goods", "Customs: Warehousing",
    "Customs: Refund", "Customs: Foreign Trade Policy"]
CEL_CHAPTERS = ["Company Law: Appointment and Qualification of Directors", "Company Law: Appointment and Remuneration of Managerial Personnel",
    "Company Law: Meetings of Board and Its Powers", "Company Law: Inspection, Inquiry and Investigation",
    "Company Law: Compromises, Arrangements and Amalgamations", "Company Law: Prevention of Oppression and Mismanagement",
    "Company Law: Winding Up", "Company Law: Miscellaneous Provisions",
    "Company Law: Adjudication, Special Courts, NCLT & NCLAT", "Company Law: e-Filing",
    "Securities Laws: SEBI Act, 1992, SEBI (LODR) 2015, SEBI (ICDR) 2018, SEBI (SAST) 2011 and SEBI (PIT) 2015",
    "Economic Laws: The Foreign Exchange Management Act, 1999", "Economic Laws: The Foreign Contribution Regulation Act, 2010",
    "Economic Laws: The Insolvency and Bankruptcy Code, 2016"]
SCPM_CHAPTERS = ["Introduction to Strategic Cost Management", "Modern Business Environment", "Lean System and Innovation",
    "Specialist Cost Management Techniques", "Management of Cost Strategically for Emerging Business Models",
    "Strategic Revenue Management", "Strategic Profit Management", "Introduction to Strategic Performance Management",
    "Strategic Performance Measures in Private Sector", "Strategic Performance Measures in the Not-for-Profit Organisations",
    "Preparation of Performance Reports", "Divisional Transfer Pricing", "Standard Costing", "Case Study"]
VAL_CHAPTERS = ["Introduction to Valuation", "Need and Purpose of Valuation", "Valuation Approaches and Methodologies",
    "Valuation Documentation & Report", "Valuation Standards", "Other Applications of Valuation"]
DEC_CHAPTERS = ["Governance and Management of Digital Ecosystem", "Governance, Risk and Compliance (GRC) Framework",
    "Enterprise Risk Management Framework", "Information System Security Policy",
    "Business Continuity Planning and Disaster Recovery Planning", "Information Systems Life Cycle",
    "System Acquisition and Development Methodologies", "Information Systems' Control", "Information Technology Tools",
    "Digital Data and Analysis", "Business Intelligence", "Digital Economy", "Emerging Technologies"]
OTHER_SPOM = [
    ("SET C: Risk Management", "Set C elective (chapter list not loaded)"),
    ("SET C: Sustainable Development and Sustainability Reporting", ""),
    ("SET C: Public Finance and Government Accounting", ""),
    ("SET C: The Insolvency and Bankruptcy Code, 2016", ""),
    ("SET C: International Taxation", ""),
    ("SET C: The Arbitration and Conciliation Act, 1996", ""),
    ("SET C: Forensic Accounting", ""),
    ("SET C: Financial Services and Capital Markets", ""),
    ("SET C: Forex and Treasury Management", ""),
    ("SET D: The Constitution of India & Art of Advocacy", ""),
    ("SET D: Psychology & Philosophy", ""),
    ("SET D: Entrepreneurship & Start-up Ecosystem", ""),
]
IBS_ITEMS = ["ICAI IBS Case Study Digest", "ICAI IBS Case Study Digest - Volume II",
             "ICAI weekly case studies (Notes, Assignments & Additional Guidance Content)",
             "Strategic Management - concepts and case-study practice"]

# attempts under the new scheme (Final): (label, key)
RTP_ATTEMPTS = [("May 2027 (when released)", "MAY27"), ("Nov 2026", "NOV26"), ("May 2026", "MAY26"), ("Jan 2026", "JAN26"),
                ("Sep 2025", "SEP25"), ("May 2025", "MAY25"), ("Nov 2024", "NOV24"), ("May 2024", "MAY24")]
MTP_ATTEMPTS = [("May 2027 (when released)", "MAY27"), ("Nov 2026", "NOV26"), ("May 2026", "MAY26"),
                ("Jan 2026", "JAN26"), ("Sep 2025", "SEP25")]
PYQP_ATTEMPTS = [("Nov 2026", "NOV26"), ("May 2026", "MAY26"), ("Jan 2026", "JAN26"), ("Sep 2025", "SEP25"),
                 ("May 2025", "MAY25"), ("Nov 2024", "NOV24"), ("May 2024", "MAY24")]


def _chapters(pid, titles, prefix="Ch"):
    items = []
    for n, t in enumerate(titles, 1):
        units = []
        if isinstance(t, tuple):
            t, units = t
        it = {"id": f"{pid}-{n:02d}", "title": f"{prefix} {n}: {t}", "kind": "chapter"}
        if units:
            it["units"] = units
        items.append(it)
    return items


def _revision(pid):
    items = []
    for label, key in RTP_ATTEMPTS:
        items.append({"id": f"{pid}-RTP-{key}", "title": f"RTP - {label}", "kind": "rtp"})
    for label, key in MTP_ATTEMPTS:
        for s, sn in (("I", "S1"), ("II", "S2")):
            items.append({"id": f"{pid}-MTP-{key}-{sn}", "title": f"MTP Series {s} - {label}", "kind": "mtp"})
    for label, key in PYQP_ATTEMPTS:
        items.append({"id": f"{pid}-PYQP-{key}", "title": f"PYQP (past paper + suggested answers) - {label}", "kind": "pyqp"})
    return items


def default_syllabus():
    P = []
    def paper(pid, short, name, group, source, items, note=""):
        P.append({"id": pid, "short": short, "name": name, "group": group, "source": source, "note": note, "items": items})
    paper("FR", "FR", "Paper 1 - Financial Reporting", "Group I", SRC_ICAI_FINAL,
          _chapters("FR", FR_CHAPTERS) + _revision("FR"))
    paper("AFM", "AFM", "Paper 2 - Advanced Financial Management", "Group I", SRC_ICAI_FINAL,
          _chapters("AFM", AFM_CHAPTERS) + _revision("AFM"))
    paper("AUDIT", "Audit", "Paper 3 - Advanced Auditing, Assurance and Professional Ethics", "Group I", SRC_ICAI_FINAL,
          _chapters("AUDIT", AUDIT_CHAPTERS) + _revision("AUDIT"))
    paper("DT", "DT", "Paper 4 - Direct Tax Laws & International Taxation", "Group II", SRC_ICAI_FINAL,
          _chapters("DT", DT_CHAPTERS) + _revision("DT"),
          "May 2027 onwards: Income-tax Act, 2025 (same 28 chapters)")
    paper("IDT", "IDT", "Paper 5 - Indirect Tax Laws", "Group II", SRC_ICAI_FINAL,
          _chapters("IDT", IDT_CHAPTERS) + _revision("IDT"))
    ibs = [{"id": f"IBS-{n:02d}", "title": t, "kind": "case"} for n, t in enumerate(IBS_ITEMS, 1)]
    paper("IBS", "IBS", "Paper 6 - Integrated Business Solutions (Multidisciplinary Case Study with Strategic Management)",
          "Group II", SRC_ICAI_FINAL, ibs + _revision("IBS"),
          "Case-study paper: no chapters of its own; draws on Papers 1-5 + SPOM Set A and B")
    spom_rev = lambda pid: [{"id": f"{pid}-REV", "title": "Revision / practice questions (self-added)", "kind": "revision"}]
    paper("SPOM-A", "SPOM A - CEL", "SPOM Set A (compulsory) - Corporate and Economic Laws", "SPOM",
          "https://www.icai.org/post/self-paced-online-modules-set-a-nset-2026",
          _chapters("SPOM-A", CEL_CHAPTERS) + spom_rev("SPOM-A"))
    paper("SPOM-B", "SPOM B - SCPM", "SPOM Set B (compulsory) - Strategic Cost and Performance Management", "SPOM",
          "https://www.icai.org/post/self-paced-online-modules-set-b-nset",
          _chapters("SPOM-B", SCPM_CHAPTERS) + spom_rev("SPOM-B"))
    paper("SPOM-C-VAL", "SPOM C - Valuation", "SPOM Set C (elective, yours) - Paper 8: Valuation", "SPOM",
          "https://boslive.icai.org/sm_chapter_details.php?m_id=98&p_id=70",
          _chapters("SPOM-C-VAL", VAL_CHAPTERS) + spom_rev("SPOM-C-VAL"))
    paper("SPOM-D-DEC", "SPOM D - DEC", "SPOM Set D (yours) - Paper 4: Digital Ecosystem and Controls", "SPOM",
          "https://boslive.icai.org/sm_unit_details.php?c_id=700 (units 1-5: c_id=700..704)",
          _chapters("SPOM-D-DEC", DEC_CHAPTERS) + spom_rev("SPOM-D-DEC"))
    other = [{"id": f"SPOM-OTH-{n:02d}", "title": t, "kind": "chapter"} for n, (t, _) in enumerate(OTHER_SPOM, 1)]
    paper("SPOM-OTHER", "Other SPOM", "Other SPOM Set C / Set D options (not chosen)", "SPOM",
          "https://www.icai.org/post/self-paced-online-modules-set-b-nset", other,
          "Module names only (verified list); chapter lists not loaded")
    P[-1]["optional"] = True   # not counted in overall % progress
    return {"version": 1, "scheme": "ICAI CA Final new scheme (2023), May 2027 attempt", "papers": P}


# items pre-marked as completed the first time progress is created (user said: Valuation 3 chapters done)
PRE_MARKED = {"SPOM-C-VAL-01": "2026-11-20", "SPOM-C-VAL-02": "2026-11-20", "SPOM-C-VAL-03": "2026-11-20"}


# ======================================================================
#  ROASTS / PRAISE  (roasts.json - versioned; {name} etc. are filled from today's real stats)
#  Placeholders: {name} {wasted_min} {focus_pct} {days_left} {subject} {goals_left} {chapters_equiv}
#                {warnings} {streak_min} {focus} {grade} {pct} {goals_done} {goals_total}
#  Lines whose stats are not meaningful yet (e.g. {wasted_min} when nothing is wasted) are skipped.
# ======================================================================
LINES_VERSION = 3

DEFAULT_LINES = {
    "greeting": ["Good day, {name}. All systems are online. Shall we begin the studying?",
                 "Welcome back, {name}. The syllabus has not shrunk in your absence.",
                 "Systems nominal, {name}. {days_left} days to the exam. Let us make today count."],
    # ---- state-specific warnings (used with level 1, and as the base for clean mode)
    "distracted": ["{name}, your attention appears to have wandered. The books are over here.",
                   "Sir, I am detecting a distinct lack of studying. Do try to keep up.",
                   "{name}, the ceiling is not on the syllabus.",
                   "Looking away again, {name}? The exam will not look away from you.",
                   "Focus levels dropping, {name}. I would hate to log this as a hobby.",
                   "{name}, the Chartered Accountant of your dreams is watching. Disappointed, but watching."],
    "away": ["{name}, the desk is empty. I assume the break is strategic.",
             "Sir, I have lost visual contact. Please return to your post.",
             "{name}, wherever you are, the books are still here, and so is the syllabus."],
    "drowsy": ["{name}, your eyes have been closed for some time. This is a study session, not a nap.",
               "Sir, I am detecting sleep. Splash some water on your face.",
               "{name}, I believe you are asleep. Debits and credits do not absorb themselves."],
    "distracted_clean": ["{name}, a gentle reminder: please return to your studies.",
                         "Your focus has drifted a little, {name}. Back to the books when you are ready."],
    "away_clean": ["{name}, I can no longer see you. Please return to your desk when you are ready."],
    "drowsy_clean": ["{name}, you seem to be getting sleepy. A short stretch might help."],
    # ---- roast level 1: mild nudges (few warnings, little time wasted)
    "roast_1": [
        "{name}, your attention appears to have wandered. {subject} is waiting for you.",
        "Gentle reminder, {name}: the exam is in {days_left} days, and it will not postpone itself.",
        "{name}, that is {wasted_min} minutes off task today. Let us not make it a habit.",
        "Eyes on the book, {name}. {goals_left} goals are still pending.",
        "A small drift, {name}. Come back to {subject} and we shall say no more.",
        "Sir, I am detecting a lapse in concentration. Do try to keep up.",
        "{name}, the ceiling is not on the syllabus.",
        "Focus is at {focus_pct} percent today, {name}. There is room to improve.",
        "Looking away again, {name}? The exam will not look away from you.",
        "{name}, {goals_left} goals remain. Shall we get back to them?",
        "Your syllabus is patient, {name}, but the calendar is not. {days_left} days left.",
        "A brief wander is fine, {name}. A long one costs you chapters.",
        "{name}, I would hate to log this as a hobby. Back to {subject}.",
        "Attention, {name}. {wasted_min} minutes lost so far. Let us stop the count here.",
        "The Chartered Accountant of your dreams is watching, {name}. Disappointed, but watching.",
        "{name}, one chapter at a time. Start with the one in front of you.",
        "Quick nudge, {name}: your focus is at {focus_pct} percent. Let us lift it.",
    ],
    # ---- roast level 2: sharp sarcasm (15+ min wasted, or 4+ warnings)
    "roast_2": [
        "{name}, {wasted_min} minutes wasted today. That is {chapters_equiv} chapters you could have finished. Impressive, in the wrong direction.",
        "Wandering again, {name}? That is warning number {warnings}. I am keeping count, even if you are not.",
        "{name}, {days_left} days to the exam and you are staring at the wall. Bold strategy.",
        "You have lost {wasted_min} minutes today. {subject} did not ask for that.",
        "{name}, your focus is {focus_pct} percent. A rank holder this is not.",
        "{goals_left} goals still pending, {name}, and you are sightseeing.",
        "I have seen faster progress from a government file, {name}. Back to {subject}.",
        "Every minute you waste, someone else solves another problem. {wasted_min} minutes so far, {name}.",
        "That is {chapters_equiv} chapters of wasted time, {name}. Do the arithmetic, you are an accountant.",
        "{name}, the exam does not grade the effort you intend to make later.",
        "Distraction number {warnings}, {name}. At this rate the books will file for abandonment.",
        "{days_left} days left, {name}. Panic is not a study technique, but it soon will be.",
        "Disappointing, {name}. {wasted_min} minutes gone and nothing to show for it.",
        "Is the wall more interesting than {subject}, {name}? Apparently so.",
        "{name}, your future self is reading these logs, and he is furious.",
        "Back to work, {name}. {wasted_min} minutes is already too many.",
        "Hello, {name}? {goals_left} goals pending and {days_left} days left. Where is your sense of urgency?",
    ],
    # ---- roast level 3: brutal, strong language (40+ min wasted, or 8+ warnings). No slurs, nothing personal.
    "roast_3": [
        "{name}, what the fuck are you doing? {wasted_min} minutes wasted. Get back to {subject}. Now.",
        "Warning number {warnings}, {name}. Are you fucking serious? {days_left} days to the exam!",
        "{wasted_min} minutes of pure bullshit, {name}. That is {chapters_equiv} chapters you threw away.",
        "Sit the fuck down and study, {name}. {goals_left} goals are still pending.",
        "{name}, your focus is {focus_pct} percent. That is fucking pathetic.",
        "Holy shit, {name}. {wasted_min} minutes. You are burning your own attempt to the ground.",
        "{days_left} days left and you are daydreaming? Wake the fuck up, {name}.",
        "Stop wasting time, {name}. Every wasted minute is a goddamn chapter you will not read.",
        "Do you want to clear CA Final or not, {name}? Because this is not how you fucking do it.",
        "{name}, you absolute clown. {warnings} warnings and {wasted_min} minutes wasted. Get your shit together.",
        "This is bullshit, {name}. {chapters_equiv} chapters of wasted time. The syllabus will not read itself, you muppet.",
        "{name}, I am running out of polite words. Get the fuck back to {subject}.",
        "Seriously, {name}? {goals_left} goals pending and you are looking at the fucking scenery?",
        "Your rivals are studying right now, {name}, and you have wasted {wasted_min} minutes. Fuck that. Move.",
        "{name}, this is useless behaviour. Focus, or admit you are fine with failing.",
        "Fucking hell, {name}. {focus_pct} percent focus. Is that your best?",
        "No more excuses, {name}. Shut up, sit down, and study {subject}.",
        "{name}, {wasted_min} minutes down the drain. Un-fucking-believable.",
        "Damn it, {name}, {days_left} days left! Stop pissing about and open the book.",
    ],
    # ---- clean mode (replaces every roast level; no strong language)
    "roast_clean": [
        "{name}, a gentle reminder: please return to your studies.",
        "Your focus has drifted a little, {name}. Back to {subject} when you are ready.",
        "{name}, you have about {wasted_min} minutes of drift today. A fresh start is one glance away.",
        "Time to refocus, {name}. {goals_left} goals are still waiting for you.",
        "{name}, the exam is in {days_left} days. A little focus now goes a long way.",
        "Let us bring your attention back, {name}. {subject} is ready when you are.",
        "A short drift, {name}. Take a breath and return to the page.",
        "{name}, your focus is at {focus_pct} percent. You can lift it from here.",
        "Please return to your desk and your books, {name}. You are doing well overall.",
        "{name}, about {chapters_equiv} chapters of time have slipped by today. Let us win some back.",
        "Gentle nudge, {name}: the next chapter is waiting.",
        "Steady, {name}. One calm, focused block and you are back on track.",
        "{name}, I believe in you. Back to {subject}, one page at a time.",
        "Focus check, {name}. Shall we get back to the plan for today?",
        "{name}, a small stretch and a sip of water, then back to the books.",
        "Your goals are still within reach, {name}. {goals_left} remain. Let us go.",
        "Attention drifting, {name}. Let us gently steer it back to {subject}.",
    ],
    "returned": ["Welcome back, {name}. Focus restored.", "Attention recovered. Well done, {name}.",
                 "There we are, {name}. Back on target.", "Focus re-established. Carry on, {name}."],
    "motivate": ["{name}, every chapter you finish is one less between you and the May attempt. Keep going.",
                 "You have done harder things than this, {name}. One more chapter.",
                 "Small, steady sessions win exams, {name}. Another focused block starts now.",
                 "Rank holders are made on the days they did not feel like studying. Today is one of those days, {name}.",
                 "{days_left} days is plenty if you use each one, {name}."],
    "carried": ["{name}, you have unfinished goals from yesterday. Shall I move them to today?"],
    # ---- praise
    "streak_25": [
        "Twenty-five minutes of unbroken focus, {name}. Splendid.",
        "That is {streak_min} minutes without a single lapse, {name}. Keep it going.",
        "Twenty-five minute streak, {name}. This is how rank holders work.",
        "Not one wandering glance in {streak_min} minutes, {name}. Superb.",
        "{name}, a clean twenty-five minute block. Take a one minute stretch if you like, then go again.",
        "Focus streak: {streak_min} minutes. Well done, {name}.",
        "Steady hands, steady eyes, {name}. {streak_min} minutes locked in.",
        "Impressive discipline, {name}. {streak_min} minutes in the zone.",
    ],
    "streak_50": [
        "Fifty minutes of unbroken focus, {name}. That is exceptional.",
        "{streak_min} minutes without a lapse. You are in the zone, {name}.",
        "Fifty minute streak, {name}. The May attempt should be nervous.",
        "{name}, fifty minutes of pure concentration. Take a proper break, you have earned it.",
        "Remarkable, {name}. {streak_min} minutes and not once did you look away.",
        "Elite focus, {name}. Fifty minutes locked on {subject}.",
        "That is a fifty minute streak, {name}. Marvellous work.",
        "{name}, this is what a rank holder's afternoon looks like. {streak_min} minutes straight.",
    ],
    "goal_done": [
        "Goal complete, {name}. One step closer to the attempt.",
        "Another item ticked off, {name}. Splendid.",
        "Nicely done, {name}. The pending list shrinks to {goals_left}.",
        "That is one more down, {name}. {goals_left} to go.",
        "Well done, {name}. Progress is progress.",
        "Chapter conquered, {name}. {days_left} days left and you are moving.",
        "Excellent, {name}. The syllabus is a little smaller now.",
        "Ticked and done, {name}. Keep the momentum.",
        "Another one in the bag, {name}. Rank holders do exactly this.",
    ],
    "all_goals": [
        "All of today's goals are complete, {name}. You have earned a break.",
        "Every goal done, {name}. A flawless plan execution.",
        "Plan cleared, {name}. Tomorrow's version of you says thank you.",
        "Zero goals left, {name}. Outstanding. Rest well, or add one more if you are feeling dangerous.",
        "That is the whole list, {name}. Superb work today.",
        "All goals ticked, {name}. This is how attempts are cleared.",
        "Clean sweep, {name}. {days_left} days to go and you are ahead of the plan.",
    ],
    "high_focus": [
        "Your focus is above {pct} percent this session, {name}. Excellent.",
        "{pct} percent focus, {name}. That is rank holder territory.",
        "Outstanding concentration this session, {name}. {pct} percent and counting.",
        "{name}, {pct} percent focus. I have nothing to roast. Frankly, it is unsettling.",
        "Superb session, {name}. {focus} focused at {pct} percent.",
        "High focus confirmed, {name}. {pct} percent. Keep this standard.",
        "Eighty percent and above, {name}. The syllabus is quaking.",
    ],
    "personal_best": [
        "New personal best, {name}! More focused time today than any day on record.",
        "Record broken, {name}. {focus} focused today, your best yet.",
        "Personal best, {name}. Today beats every previous day. Brilliant.",
        "{name}, that is your most focused day ever. Be proud of it.",
        "A new record for focus, {name}: {focus} so far. Magnificent.",
        "History made, {name}. Your best focused day on record, and it is not over yet.",
        "Best day ever, {name}. {focus} of focus. Remember how this feels.",
    ],
    # ---- end-of-day verdicts by grade
    "verdict_S": [
        "Grade S, {name}. {focus} of focus at {pct} percent. Absolutely magnificent. Rank holder behaviour.",
        "Grade S today, {name}. {pct} percent focus over {focus}, and {goals_done} of {goals_total} goals done. The May attempt should be nervous.",
        "A perfect day, {name}. Grade S. Sleep well, you have earned every minute of it.",
        "Grade S, {name}. {focus} focused. I have no criticism whatsoever, and I am slightly concerned by that.",
        "Outstanding, {name}. Grade S. This is exactly what clearing CA Final looks like.",
    ],
    "verdict_A": [
        "Grade A, {name}. {focus} of focus at {pct} percent. Excellent work.",
        "A strong day, {name}. Grade A, {pct} percent focus. One more push and that becomes an S.",
        "Grade A today, {name}, and {goals_done} of {goals_total} goals done. Well earned.",
        "Very good, {name}. Grade A. {focus} focused, only {wasted_min} minutes lost. Keep this up for {days_left} days.",
        "Grade A, {name}. Consistency like this clears exams.",
    ],
    "verdict_B": [
        "Grade B, {name}. {focus} of focus at {pct} percent. Respectable, with room to improve.",
        "A decent day, {name}. Grade B. You lost {wasted_min} minutes that you can win back tomorrow.",
        "Grade B today, {name}. Solid, but the syllabus remains unimpressed.",
        "Not bad, {name}. Grade B, {pct} percent. Cut the distractions and this becomes an A.",
        "Grade B, {name}. {goals_done} of {goals_total} goals done. Tomorrow, aim higher.",
    ],
    "verdict_C": [
        "Grade C, {name}. {pct} percent focus and {wasted_min} minutes wasted. That is {chapters_equiv} chapters, gone.",
        "Mediocre, {name}. Grade C. The exam is in {days_left} days and it does not grade on a curve for effort.",
        "Grade C today, {name}. I have seen better from a houseplant, and the houseplant did not even try.",
        "Grade C, {name}. {focus} of focus, and {goals_left} goals still pending. Tomorrow, show up properly.",
        "A weak day, {name}. Grade C. You know you can do better, and so do I.",
        "Grade C, {name}. Average is not how you clear CA Final.",
    ],
    "verdict_F": [
        "Grade F, {name}. {pct} percent focus and {wasted_min} minutes wasted. That is {chapters_equiv} chapters you just flushed away. Fuck that, and fix it tomorrow.",
        "Grade F today, {name}. {focus} of focus. {days_left} days to the exam, and this is a joke.",
        "Failed the day, {name}. Grade F. Sort your shit out before the exam does it for you.",
        "Grade F, {name}. {goals_left} goals untouched and {wasted_min} minutes wasted. Absolutely unacceptable.",
        "That was a fucking waste of a day, {name}. Grade F. Tomorrow starts at the first alarm, no excuses.",
        "Grade F, {name}. I have seen houseplants with a better work ethic. Do better.",
    ],
    "verdict_C_clean": [
        "Grade C, {name}. {pct} percent focus. There is room to improve, and tomorrow is a fresh start.",
        "A below-average day, {name}. Grade C. Aim for fewer distractions tomorrow.",
        "Grade C today, {name}. {wasted_min} minutes slipped away. Let us win them back.",
        "Grade C, {name}. You are capable of much better. Let us plan an early start.",
    ],
    "verdict_F_clean": [
        "Grade F, {name}. {pct} percent focus today. It happens. Let us reset and make tomorrow count.",
        "A tough day, {name}. Grade F. Rest, then come back with a plan for {days_left} days.",
        "Grade F today, {name}. {wasted_min} minutes slipped by. Tomorrow is a clean slate.",
        "Grade F, {name}. Do not be discouraged. One focused session tomorrow changes the picture.",
    ],
    "verdict_none": ["Not enough tracked time today for a grade, {name}. Tomorrow, let me watch a proper session.",
                     "No full session recorded today, {name}, so no grade yet."],
}

# lines shipped in earlier versions (v1 on Jaga's PC and v2) - treated as old defaults, not as user-added lines
LEGACY_LINES = set()
for _k, _v in {
    "greeting": ["Good day, {name}. All systems are online. Shall we begin the studying?",
                 "Welcome back, {name}. The syllabus has not shrunk in your absence."],
    "goal_done": ["Goal complete, {name}. One step closer to the attempt.", "Another item ticked off, {name}. Splendid.",
                  "Nicely done, {name}. The pending list shrinks."],
    "all_goals": ["All of today's goals are complete, {name}. You have earned a break."],
    "verdict_low": ["{name}, you focused for {focus}, which is {pct} percent. I have seen better from a houseplant.",
                    "{focus} of focus today, {name}. Tomorrow will be better, or at least, I will keep saying so."],
    "verdict_mid": ["{name}, {focus} of focus, {pct} percent. Respectable, with room for improvement.",
                    "Not bad, {name}. {focus} focused. The syllabus remains unimpressed."],
    "verdict_high": ["Excellent work, {name}. {focus} of focus at {pct} percent. Rank holder behaviour.",
                     "Outstanding, {name}. {pct} percent focus over {focus}. The May attempt should be nervous."],
}.items():
    LEGACY_LINES.update(_v)
for _k in ("distracted", "away", "drowsy", "distracted_clean", "away_clean", "drowsy_clean", "returned", "motivate",
           "carried"):
    LEGACY_LINES.update(DEFAULT_LINES[_k])
LEGACY_OBSOLETE_KEYS = ("verdict_low", "verdict_mid", "verdict_high")   # replaced by verdict_S..F


class _Safe(dict):
    def __missing__(self, key):
        return ""


def fill(line, ctx):
    try:
        return line.format_map(_Safe(ctx))
    except Exception:
        return line


_STAT_RE = re.compile(r"\{(\w+)\}")


def line_usable(line, ctx):
    """False when the line quotes a stat that is not meaningful yet (so we never say '0 minutes wasted')."""
    for p in set(_STAT_RE.findall(line)):
        if p in ("wasted_min", "chapters_equiv") and ctx.get("wasted_min", 0) < 2:
            return False
        if p == "focus_pct" and (ctx.get("tracked_min", 0) < 5 or ctx.get("focus_pct", 0) >= 85):
            return False
        if p == "days_left" and (ctx.get("days_left") is None or ctx.get("days_left", 0) <= 0):
            return False
        if p == "goals_left" and not ctx.get("goals_left"):
            return False
        if p in ("goals_done", "goals_total") and not ctx.get("goals_total"):
            return False
        if p == "warnings" and ctx.get("warnings", 0) < 1:
            return False
    return True


def lines_counts(lines):
    return {k: len(v) for k, v in lines.items() if isinstance(v, list)}


def merge_lines(disk, defaults=None):
    """Upgrade an older/unversioned roasts.json: new defaults + any lines the user added themselves."""
    defaults = defaults or DEFAULT_LINES
    out = {}
    for k, base in defaults.items():
        mine = [l for l in (disk.get(k) or []) if isinstance(l, str) and l not in base and l not in LEGACY_LINES]
        out[k] = list(base) + mine
    for k, v in disk.items():     # keys we do not know: the user's own categories
        if k in ("version",) or k in out or k in LEGACY_OBSOLETE_KEYS or not isinstance(v, list):
            continue
        out[k] = [l for l in v if isinstance(l, str)]
    return out


def load_lines(base=None):
    """Load roasts.json. Missing/older version -> merge new defaults (keeping user lines), back up, rewrite."""
    path = os.path.join(base or BASE_DIR, "roasts.json")
    data = _read_json(path, None)
    if not isinstance(data, dict):
        merged = {k: list(v) for k, v in DEFAULT_LINES.items()}
        out = dict(version=LINES_VERSION, **merged)
        try:
            _atomic_write_json(path, out)
        except OSError:
            pass
        return merged
    try:
        ver = int(data.get("version", 0))
    except (TypeError, ValueError):
        ver = 0
    if ver < LINES_VERSION:
        try:
            _atomic_write_json(os.path.join(base or BASE_DIR, f"roasts_v{ver}_backup.json"), data)
        except OSError:
            pass
        merged = merge_lines(data)
        try:
            _atomic_write_json(path, dict(version=LINES_VERSION, **merged))
        except OSError:
            pass
        return merged
    merged = {k: list(v) for k, v in DEFAULT_LINES.items()}      # same version: the file wins, gaps filled
    for k, v in data.items():
        if isinstance(v, list) and v:
            merged[k] = [l for l in v if isinstance(l, str)]
    return merged

# ======================================================================
#  STORAGE: syllabus, progress, daily goals, study notes, focus logs
# ======================================================================
CORE_KINDS = ("chapter", "case")          # counted in "% complete"
KIND_LABEL = {"chapter": "Chapter", "case": "Case study", "rtp": "RTP", "mtp": "MTP", "pyqp": "PYQP",
              "revision": "Revision", "task": "Task"}


def _atomic_write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class Syllabus:
    """syllabus.json (auto-created, editable) -> papers/items lookups."""

    def __init__(self, base=None):
        self.path = os.path.join(base or BASE_DIR, "syllabus.json")
        data = _read_json(self.path, None)
        if not data or not isinstance(data.get("papers"), list) or not data["papers"]:
            data = default_syllabus()
            try:
                _atomic_write_json(self.path, data)
            except OSError:
                pass
        self.data = data
        self.papers = data["papers"]
        self.item = {}
        self.paper_of = {}
        for p in self.papers:
            for it in p["items"]:
                self.item[it["id"]] = it
                self.paper_of[it["id"]] = p

    def paper(self, pid):
        for p in self.papers:
            if p["id"] == pid:
                return p
        return None

    def subjects(self):
        return [p["short"] for p in self.papers]


class Progress:
    """syllabus_progress.json: {items: {id: {done, date, note}}} - survives restarts and days."""

    def __init__(self, base=None):
        self.path = os.path.join(base or BASE_DIR, "syllabus_progress.json")
        data = _read_json(self.path, None)
        if data is None:
            data = {"version": 1, "items": {}}
            for iid, d in PRE_MARKED.items():
                data["items"][iid] = {"done": True, "date": d, "note": "pre-marked"}
            try:
                _atomic_write_json(self.path, data)
            except OSError:
                pass
        self.data = data
        self.items = data.setdefault("items", {})

    def save(self):
        try:
            _atomic_write_json(self.path, self.data)
        except OSError as e:
            print("Could not save progress:", e)

    def is_done(self, iid):
        return bool(self.items.get(iid, {}).get("done"))

    def get(self, iid):
        return self.items.get(iid, {})

    def set_done(self, iid, done, date=None, note=""):
        if done:
            self.items[iid] = {"done": True, "date": date or today_str(), "note": note}
        else:
            self.items.pop(iid, None)
        self.save()


def paper_stats(syl, prog, paper):
    core = [i for i in paper["items"] if i["kind"] in CORE_KINDS]
    rev = [i for i in paper["items"] if i["kind"] not in CORE_KINDS]
    cd = sum(prog.is_done(i["id"]) for i in core)
    rd = sum(prog.is_done(i["id"]) for i in rev)
    pct = 100.0 * cd / len(core) if core else 0.0
    return SimpleNamespace(done=cd, total=len(core), pct=pct, rev_done=rd, rev_total=len(rev))


def overall_stats(syl, prog):
    d = t = 0
    for p in syl.papers:
        if p.get("optional"):
            continue
        s = paper_stats(syl, prog, p)
        d += s.done
        t += s.total
    return SimpleNamespace(done=d, total=t, pct=100.0 * d / t if t else 0.0)


# ---------- study file (what I'm studying now + completed list) ----------
def study_path(day):
    os.makedirs(log_dir(), exist_ok=True)
    return os.path.join(log_dir(), f"study_{day}.json")


def load_study(day):
    data = _read_json(study_path(day), None)
    if data is None:
        data = {"date": day, "subject": "", "topic": "", "item_id": None, "completed": []}
        try:  # carry the 'currently studying' selection over from the most recent earlier day
            prev = sorted(f for f in os.listdir(log_dir()) if f.startswith("study_") and f[6:16] < day)
            if prev:
                old = _read_json(os.path.join(log_dir(), prev[-1]), {})
                for k in ("subject", "topic", "item_id"):
                    data[k] = old.get(k, data[k])
        except OSError:
            pass
    data.setdefault("completed", [])
    return data


def save_study(day, data):
    try:
        _atomic_write_json(study_path(day), data)
    except OSError as e:
        print("Could not save study notes:", e)


# ---------- daily goals ----------
def goals_path(day):
    os.makedirs(log_dir(), exist_ok=True)
    return os.path.join(log_dir(), f"goals_{day}.json")


def load_goals(day):
    data = _read_json(goals_path(day), None) or {}
    data.setdefault("date", day)
    data.setdefault("target_hours", None)
    data.setdefault("items", [])
    return data


def save_goals(day, data):
    try:
        _atomic_write_json(goals_path(day), data)
    except OSError as e:
        print("Could not save goals:", e)


def _uid():
    return f"g{int(time.time() * 1000) % 10**10}{np.random.randint(100, 999)}"


class Store:
    """Glue: syllabus + progress + goals + study notes, kept consistent with each other."""

    def __init__(self, base=None):
        self.syl = Syllabus(base)
        self.prog = Progress(base)
        self.day = today_str()
        self.study = load_study(self.day)
        self._goals = {}

    def roll_day(self):
        d = today_str()
        if d != self.day:
            self.day = d
            self.study = load_study(d)
            self._goals = {}
        return self.day

    def tomorrow(self):
        return (dt.date.fromisoformat(self.day) + dt.timedelta(days=1)).isoformat()

    def yesterday(self):
        return (dt.date.fromisoformat(self.day) - dt.timedelta(days=1)).isoformat()

    def goals(self, day):
        if day not in self._goals:
            self._goals[day] = load_goals(day)
        return self._goals[day]

    def save_goals(self, day):
        save_goals(day, self.goals(day))

    # --- plan editing
    def add_goal(self, day, title, item_id=None, carried_from=None):
        g = self.goals(day)
        title = title.strip()
        if not title:
            return None
        for it in g["items"]:
            if (item_id and it.get("item_id") == item_id) or (
                    not item_id and not it.get("item_id") and it["title"].lower() == title.lower()):
                return None  # already planned
        paper = self.syl.paper_of[item_id]["short"] if item_id and item_id in self.syl.paper_of else ""
        done = bool(item_id and self.prog.is_done(item_id))
        entry = {"uid": _uid(), "title": title, "paper": paper, "item_id": item_id, "done": done,
                 "done_time": "(already done)" if done else None, "carried_from": carried_from}
        g["items"].append(entry)
        self.save_goals(day)
        return entry

    def add_syllabus_goal(self, day, item_id):
        it = self.syl.item.get(item_id)
        return self.add_goal(day, it["title"], item_id) if it else None

    def remove_goal(self, day, uid):
        g = self.goals(day)
        g["items"] = [i for i in g["items"] if i["uid"] != uid]
        self.save_goals(day)

    def set_target(self, day, hours):
        self.goals(day)["target_hours"] = hours
        self.save_goals(day)

    # --- ticking
    def _note_completed(self, item_id, title, paper, done):
        comp = self.study["completed"]
        if done:
            if not any(c.get("id") == item_id for c in comp):
                comp.append({"time": dt.datetime.now().strftime("%H:%M:%S"), "subject": paper, "item": title,
                             "id": item_id})
        else:
            self.study["completed"] = [c for c in comp if c.get("id") != item_id]
        save_study(self.day, self.study)

    def toggle_goal(self, day, uid, done):
        g = self.goals(day)
        for it in g["items"]:
            if it["uid"] != uid:
                continue
            it["done"] = bool(done)
            it["done_time"] = dt.datetime.now().strftime("%H:%M") if done else None
            if it.get("item_id"):
                self.prog.set_done(it["item_id"], done)
                if day == self.day:
                    self._note_completed(it["item_id"], it["title"], it["paper"], done)
            elif day == self.day:
                comp = [c for c in self.study["completed"] if c.get("goal") != uid]
                if done:
                    comp.append({"time": dt.datetime.now().strftime("%H:%M:%S"), "subject": it.get("paper") or "Task",
                                 "item": it["title"], "id": None, "goal": uid})
                self.study["completed"] = comp
                save_study(self.day, self.study)
            break
        self.save_goals(day)
        # a chapter ticked here may also be planned on the other day - keep them in step
        for other in (self.day, self.tomorrow()):
            if other != day:
                self._sync_goal_days(other)

    def _sync_goal_days(self, day):
        g = self.goals(day)
        ch = False
        for gi in g["items"]:
            iid = gi.get("item_id")
            if iid and gi["done"] != self.prog.is_done(iid):
                gi["done"] = self.prog.is_done(iid)
                gi["done_time"] = dt.datetime.now().strftime("%H:%M") if gi["done"] else None
                ch = True
        if ch:
            self.save_goals(day)

    def toggle_item(self, item_id, done):
        """Tick/untick a syllabus item from the Syllabus tab (keeps goals in step)."""
        it = self.syl.item.get(item_id)
        if not it:
            return
        self.prog.set_done(item_id, done)
        self._note_completed(item_id, it["title"], self.syl.paper_of[item_id]["short"], done)
        for day in (self.day, self.tomorrow()):
            self._sync_goal_days(day)

    def mark_free_completed(self, subject, text):
        self.study["completed"].append({"time": dt.datetime.now().strftime("%H:%M:%S"), "subject": subject,
                                        "item": text, "id": None})
        save_study(self.day, self.study)

    # --- carried over from yesterday
    def carried_over(self):
        y = self.goals(self.yesterday())
        have = {(i.get("item_id") or i["title"].lower()) for i in self.goals(self.day)["items"]}
        out = []
        for it in y["items"]:
            if it["done"] or it.get("moved_to"):
                continue
            if it.get("item_id") and self.prog.is_done(it["item_id"]):
                continue
            if (it.get("item_id") or it["title"].lower()) in have:
                continue
            out.append(it)
        return out

    def move_carried(self):
        n = 0
        for it in list(self.carried_over()):
            if self.add_goal(self.day, it["title"], it.get("item_id"), carried_from=self.yesterday()):
                n += 1
            it["moved_to"] = self.day
        self.save_goals(self.yesterday())
        return n

    def goal_counts(self, day=None):
        g = self.goals(day or self.day)
        return sum(1 for i in g["items"] if i["done"]), len(g["items"])


# ---------- focus logs ----------
LOG_HEADER = ["time", "state", "seconds", "subject", "topic"]


def log_path(day):
    os.makedirs(log_dir(), exist_ok=True)
    return os.path.join(log_dir(), f"{day}.csv")


def _ensure_log_header(path):
    """Create the CSV, or upgrade an older 3-column log in place."""
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_HEADER)
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] != LOG_HEADER:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(LOG_HEADER)
            for r in rows[1:]:
                w.writerow((r + ["", ""])[:5])


class LogWriter:
    """Appends one row per ~10 s. If the CSV is locked (open in Excel) rows are kept and written on the next try,
    so a locked file can never crash the tracker or lose time."""

    def __init__(self):
        self.backlog = []          # (path, row) not yet on disk

    def write(self, state, secs, subject, topic):
        path = log_path(today_str())
        self.backlog.append((path, [dt.datetime.now().strftime("%H:%M:%S"), state, f"{secs:.1f}", subject, topic]))
        self.flush()

    def flush(self):
        try:
            while self.backlog:
                path, row = self.backlog[0]
                _ensure_log_header(path)
                with open(path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
                self.backlog.pop(0)
        except OSError as e:
            if len(self.backlog) > 20000:
                del self.backlog[:1000]
            log_error("log write (file locked?)", note=f"{len(self.backlog)} rows waiting: {e}")


def read_log(day):
    path = os.path.join(log_dir(), f"{day}.csv")
    rows = []
    if os.path.exists(path):
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f):
                    try:
                        rows.append({"date": day, "time": r.get("time") or "", "state": r.get("state") or "",
                                     "seconds": float(r.get("seconds") or 0), "subject": r.get("subject") or "",
                                     "topic": r.get("topic") or ""})
                    except (ValueError, TypeError):
                        pass
        except (OSError, csv.Error):
            pass
    return rows


def all_log_days():
    try:
        return sorted(f[:-4] for f in os.listdir(log_dir())
                      if f.endswith(".csv") and len(f) == 14 and f[4] == "-" and f[7] == "-")
    except OSError:
        return []


def today_focus_so_far(day):
    return sum(r["seconds"] for r in read_log(day) if r["state"] == "focused")


def report(day):
    rows = read_log(day)
    if not rows:
        print(f"No focus log for {day}.")
        return
    totals = {"focused": 0.0, "distracted": 0.0, "away": 0.0, "drowsy": 0.0}
    hourly = {}
    for r in rows:
        totals[r["state"]] = totals.get(r["state"], 0.0) + r["seconds"]
        hourly.setdefault(r["time"][:2], 0.0)
        if r["state"] == "focused":
            hourly[r["time"][:2]] += r["seconds"]
    tracked = sum(totals.values())
    pct = 100 * totals["focused"] / tracked if tracked else 0
    print(f"\n===== Focus report for {day} =====")
    print(f"Tracked from {rows[0]['time']} to {rows[-1]['time']}")
    print(f"Total time at the camera : {fmt(tracked)}")
    print(f"Actually focused         : {fmt(totals['focused'])}  ({pct:.0f}%)")
    print(f"Distracted (looking away): {fmt(totals['distracted'])}")
    print(f"Drowsy (eyes closed)     : {fmt(totals['drowsy'])}")
    print(f"Away from desk           : {fmt(totals['away'])}")
    wasted = totals["distracted"] + totals["away"] + totals["drowsy"]
    print(f"TIME WASTED              : {fmt(wasted)}  (about {fmt_num(wasted / 60 / MIN_PER_CHAPTER)} chapters)")
    subj = defaultdict(float)
    for r in rows:
        if r["state"] == "focused":
            subj[r["subject"] or "(not set)"] += r["seconds"]
    if subj:
        print("\nFocused time by subject:")
        for s, v in sorted(subj.items(), key=lambda kv: -kv[1]):
            print(f"  {s:<22} {fmt(v)}")
    print("\nFocused minutes by hour:")
    for hr in sorted(hourly):
        mins = hourly[hr] / 60
        print(f"  {hr}:00  {'#' * int(mins // 2):<30} {mins:.0f} min")
    try:
        st = Store()
        d, n = st.goal_counts(day)
        tgt = st.goals(day).get("target_hours")
        if n or tgt:
            print(f"\nGoals: {d} of {n} done" + (f"; focus target {tgt}h, actual {totals['focused']/3600:.1f}h" if tgt else ""))
        o = overall_stats(st.syl, st.prog)
        print(f"Syllabus overall: {o.done}/{o.total} chapters ({o.pct:.0f}%)")
    except Exception:
        pass
    try:
        ctx = day_report_ctx(day)
        text = verdict_for(load_lines(), ctx, clean=bool(load_settings().get("clean_mode")))
        print(f"\nGRADE: {ctx['grade']}" + ("   (S>=85% & 6h, A>=75%, B>=60%, C>=45%, else F; goals adjust it)"
                                         if ctx["grade"] != "-" else "   (under 10 minutes tracked)"))
        if text:
            print("Verdict: " + text)
    except Exception as e:  # noqa
        print("(grade unavailable:", e, ")")
    print()


# ======================================================================
#  BEEP (non-blocking)
# ======================================================================
class Beeper:
    def __init__(self, muted=False):
        self.muted = muted
        self._busy = False

    def toggle(self):
        self.muted = not self.muted
        return self.muted

    def _run(self):
        try:
            if winsound is not None:
                winsound.Beep(1000, 220)
                winsound.Beep(1500, 260)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass
        finally:
            self._busy = False

    def beep(self):
        if self.muted or self._busy:
            return
        self._busy = True
        threading.Thread(target=self._run, daemon=True).start()

    def _chime_run(self):
        try:
            if winsound is not None:
                for f, ms in ((880, 120), (1175, 120), (1568, 120), (2093, 260)):   # rising gold chime
                    winsound.Beep(f, ms)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass
        finally:
            self._busy = False

    def chime(self):
        """Praise chime. Respects the beep mute."""
        if self.muted or self._busy:
            return False
        self._busy = True
        threading.Thread(target=self._chime_run, daemon=True).start()
        return True


# ---------- settings.json (sensitivity, exam date, roast / clean mode) ----------
DEFAULT_SETTINGS = {"sensitivity": "Normal",
                    "exam_date": "2027-05-01",   # approximate: ICAI had not published May 2027 dates - edit me
                    "roast": True, "clean_mode": False, "mic": True,
                    "wake_required": True,
                    "window": None}           # remembered {"w","h","x","y","zoomed"} of the main window    # false = also accept an unmistakable start-study/mark/add command with no "Jarvis"


def load_settings():
    d = dict(DEFAULT_SETTINGS)
    d.update({k: v for k, v in _read_json(os.path.join(BASE_DIR, "settings.json"), {}).items() if k in DEFAULT_SETTINGS})
    return d


def save_settings(d):
    try:
        _atomic_write_json(os.path.join(BASE_DIR, "settings.json"), d)
    except OSError:
        pass


# ======================================================================
#  GRADES, STATS CONTEXT, ROAST LEVELS
# ======================================================================
GRADE_ORDER = "FCBAS"
MIN_GRADE_TRACKED_SECONDS = 600          # under 10 minutes tracked: no grade
ROAST_L2_WASTED_MIN, ROAST_L2_WARNINGS = 15, 4
ROAST_L3_WASTED_MIN, ROAST_L3_WARNINGS = 40, 8
MIN_PER_CHAPTER = 90.0
WASTE_STATES = ("distracted", "away", "drowsy")

SUBJECT_SPEECH = {"FR": "Financial Reporting", "AFM": "A F M", "Audit": "Audit", "DT": "Direct Tax",
                  "IDT": "Indirect Tax", "IBS": "I B S", "SPOM A - CEL": "Corporate and Economic Laws",
                  "SPOM B - SCPM": "Strategic Cost", "SPOM C - Valuation": "Valuation",
                  "SPOM D - DEC": "Digital Ecosystem"}


def grade_day(focus_s, tracked_s, goals_done=0, goals_total=0):
    """S >=85% focus and >=6h; A >=75%; B >=60%; C >=45%; else F.
    Goals: all planned goals done -> one grade up (never to S); under half done (of 2+) -> one grade down.
    Returns '-' when under 10 minutes were tracked."""
    if tracked_s < MIN_GRADE_TRACKED_SECONDS:
        return "-"
    pct = 100.0 * focus_s / tracked_s
    if pct >= 85 and focus_s >= 6 * 3600:
        g = "S"
    elif pct >= 75:
        g = "A"
    elif pct >= 60:
        g = "B"
    elif pct >= 45:
        g = "C"
    else:
        g = "F"
    i = GRADE_ORDER.index(g)
    if goals_total > 0:
        ratio = goals_done / goals_total
        if ratio >= 1.0 and i < GRADE_ORDER.index("A"):
            i += 1
        elif ratio < 0.5 and goals_total >= 2 and i > 0:
            i -= 1
    return GRADE_ORDER[i]


def roast_level(wasted_min, warnings):
    if wasted_min >= ROAST_L3_WASTED_MIN or warnings >= ROAST_L3_WARNINGS:
        return 3
    if wasted_min >= ROAST_L2_WASTED_MIN or warnings >= ROAST_L2_WARNINGS:
        return 2
    return 1


def days_until(exam_date, from_day=None):
    try:
        d = dt.date.fromisoformat(exam_date)
        base = dt.date.fromisoformat(from_day) if from_day else dt.date.today()
        return (d - base).days
    except Exception:
        return None


def speakable_subject(short):
    if not short:
        return "your syllabus"
    return SUBJECT_SPEECH.get(short, short.replace(" - ", " ").replace("-", " "))


def fmt_num(v):
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def build_ctx(day, focus_s, waste_s, tracked_s=None, subject="", goals_done=0, goals_total=0, warnings=0,
              exam_date=None, name=None):
    """Everything a line can quote, from real numbers."""
    tracked_s = tracked_s if tracked_s is not None else focus_s + waste_s
    wasted_min = int(waste_s // 60)
    pct = int(round(100.0 * focus_s / tracked_s)) if tracked_s > 0 else 0
    ce = max(0.1, waste_s / 60.0 / MIN_PER_CHAPTER) if waste_s >= 60 else 0.0
    return {"name": name or USER_NAME, "wasted_min": wasted_min, "tracked_min": int(tracked_s // 60),
            "focus_pct": pct, "pct": pct, "days_left": days_until(exam_date or DEFAULT_SETTINGS["exam_date"], day),
            "subject": speakable_subject(subject), "goals_left": max(0, goals_total - goals_done),
            "goals_done": goals_done, "goals_total": goals_total, "chapters_equiv": fmt_num(ce),
            "warnings": warnings, "level": roast_level(wasted_min, warnings), "focus": spoken_duration(focus_s),
            "wasted": spoken_duration(waste_s), "grade": grade_day(focus_s, tracked_s, goals_done, goals_total),
            "streak_min": 0}


def day_totals(day):
    t = {"focused": 0.0, "distracted": 0.0, "away": 0.0, "drowsy": 0.0}
    for r in read_log(day):
        t[r["state"]] = t.get(r["state"], 0.0) + r["seconds"]
    return t


def best_focus_before(day):
    best = 0.0
    for d in all_log_days():
        if d < day:
            best = max(best, today_focus_so_far(d))
    return best


def pick_line(lines, key, ctx, rng=None, last=None):
    import random
    rng = rng or random
    pool = [l for l in (lines.get(key) or []) if line_usable(l, ctx)]
    if not pool:
        return ""
    opts = [l for l in pool if l != last] or pool
    return fill(rng.choice(opts), ctx)


def verdict_for(lines, ctx, clean=False, rng=None):
    """End-of-day verdict text for ctx['grade'] (clean variants for C/F in clean mode)."""
    g = ctx.get("grade", "-")
    if g == "-":
        return pick_line(lines, "verdict_none", ctx, rng)
    key = f"verdict_{g}"
    if clean and lines.get(key + "_clean"):
        key += "_clean"
    return pick_line(lines, key, ctx, rng)


def day_report_ctx(day, store=None, settings=None):
    """ctx for a whole day, from the logs (+ goals/warnings if a Store is given)."""
    settings = settings or load_settings()
    t = day_totals(day)
    waste = sum(t[s] for s in WASTE_STATES)
    gd = gt = 0
    warns = 0
    try:
        st = store or Store()
        gd, gt = st.goal_counts(day)
        warns = int(load_study(day).get("warnings", 0))
    except Exception:
        pass
    return build_ctx(day, t["focused"], waste, t["focused"] + waste, "", gd, gt, warns, settings.get("exam_date"))

# ======================================================================
#  EXCEL  (FocusLog.xlsx - always rebuilt from ALL logs)
# ======================================================================
EXCEL_NAME = "FocusLog.xlsx"
EXCEL_PENDING = "FocusLog_pending.xlsx"
_excel_lock = threading.Lock()


def _study_days():
    try:
        return sorted(f[6:-5] for f in os.listdir(log_dir()) if f.startswith("study_") and f.endswith(".json"))
    except OSError:
        return []


def _goal_days():
    try:
        return sorted(f[6:-5] for f in os.listdir(log_dir()) if f.startswith("goals_") and f.endswith(".json"))
    except OSError:
        return []


def _EXAM_DATE_FOR_EXCEL():
    return load_settings().get("exam_date")


def _LINES_FOR_EXCEL():
    return load_lines()


def _CLEAN_FOR_EXCEL():
    return load_settings().get("clean_mode")


def build_excel(base=None):
    """Rebuild FocusLog.xlsx. Returns (path, notice). notice is '' on a clean save."""
    with _excel_lock:
        return _build_excel(base or BASE_DIR)


def _build_excel(base):
    try:
        from openpyxl import Workbook
        from openpyxl.chart import BarChart, Reference
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None, "openpyxl is not installed (python -m pip install openpyxl)"

    syl = Syllabus(base)
    prog = Progress(base)
    HDR_FILL = PatternFill("solid", fgColor="0B1F3A")
    HDR_FONT = Font(bold=True, color="00E5FF", name="Consolas")
    BODY = Font(name="Segoe UI", size=10)
    thin = Side(style="thin", color="D0D7E2")
    BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
    GREEN = PatternFill("solid", fgColor="D8F5E3")
    RED = PatternFill("solid", fgColor="FDE2E2")
    ALT = PatternFill("solid", fgColor="F3F7FB")

    def sheet(wb, title, headers, rows, widths, first=False):
        ws = wb.active if first else wb.create_sheet()
        ws.title = title
        ws.append(headers)
        for r in rows:
            ws.append(r)
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=c)
            cell.fill, cell.font, cell.border = HDR_FILL, HDR_FONT, BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.column_dimensions[get_column_letter(c)].width = widths[c - 1]
        ws.row_dimensions[1].height = 30
        for ri in range(2, len(rows) + 2):
            for c in range(1, len(headers) + 1):
                cell = ws.cell(row=ri, column=c)
                cell.font, cell.border = BODY, BORDER
                if ri % 2 == 1:
                    cell.fill = ALT
        ws.freeze_panes = "A2"
        if rows:
            ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"
        return ws

    days = all_log_days()
    all_rows = []
    for d in days:
        all_rows.extend(read_log(d))
    studies = {d: _read_json(os.path.join(log_dir(), f"study_{d}.json"), {}) for d in _study_days()}
    goals = {d: load_goals(d) for d in _goal_days()}

    # --- Daily Summary
    daily = []
    for d in days:
        tot = defaultdict(float)
        subj = defaultdict(float)
        for r in all_rows:
            if r["date"] == d:
                tot[r["state"]] += r["seconds"]
                if r["state"] == "focused" and r["subject"]:
                    subj[r["subject"]] += r["seconds"]
        tracked = sum(tot.values())
        pct = tot["focused"] / tracked if tracked else 0
        done_n = len(studies.get(d, {}).get("completed", []))
        gl = goals.get(d, {}).get("items", [])
        gdone, gtot = sum(1 for i in gl if i.get("done")), len(gl)
        waste = tot["distracted"] + tot["away"] + tot["drowsy"]
        gr = grade_day(tot["focused"], tracked, gdone, gtot)
        ctx = build_ctx(d, tot["focused"], waste, tracked, "", gdone, gtot, int(studies.get(d, {}).get("warnings", 0)),
                        _EXAM_DATE_FOR_EXCEL(), name=USER_NAME)
        verdict = verdict_for(_LINES_FOR_EXCEL(), ctx, clean=bool(_CLEAN_FOR_EXCEL()), rng=random.Random(d)) \
            if gr != "-" else "Not enough tracked time for a grade"
        daily.append([d, tracked / 86400, tot["focused"] / 86400, tot["distracted"] / 86400, tot["drowsy"] / 86400,
                      tot["away"] / 86400, pct, round(tot["focused"] / 3600, 2),
                      ", ".join(s for s, _ in sorted(subj.items(), key=lambda kv: -kv[1])), done_n,
                      gr if gr != "-" else "", verdict])
    wb = Workbook()
    ws = sheet(wb, "Daily Summary",
               ["Date", "Total tracked", "Focused", "Distracted", "Drowsy", "Away", "Focus %", "Focused (hours)",
                "Subjects studied", "Items completed", "Grade", "Verdict"], daily,
               [13, 14, 12, 12, 12, 12, 10, 14, 44, 14, 8, 90], first=True)
    GRADE_FILL = {"S": "FFE08A", "A": "BFEFD2", "B": "D6EAFB", "C": "FFE3B3", "F": "F8B4B4"}
    for ri in range(2, len(daily) + 2):
        gcell = ws.cell(row=ri, column=11)
        if gcell.value in GRADE_FILL:
            gcell.fill = PatternFill("solid", fgColor=GRADE_FILL[gcell.value])
        gcell.font = Font(name="Segoe UI", size=11, bold=True)
        gcell.alignment = Alignment(horizontal="center")
        ws.cell(row=ri, column=12).alignment = Alignment(wrap_text=True, vertical="top")
    for ri in range(2, len(daily) + 2):
        for c in range(2, 7):
            ws.cell(row=ri, column=c).number_format = "[h]:mm:ss"
        ws.cell(row=ri, column=7).number_format = "0%"
        ws.cell(row=ri, column=8).number_format = "0.00"
    if daily:
        ch = BarChart()
        ch.type = "col"
        ch.title = "Focused hours per day"
        ch.y_axis.title = "Hours"
        ch.x_axis.title = "Date"
        ch.add_data(Reference(ws, min_col=8, min_row=1, max_row=len(daily) + 1), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(daily) + 1))
        ch.legend = None
        ch.height, ch.width = 9, 20
        ws.add_chart(ch, "N2")

    # --- Subject Time
    agg = defaultdict(float)
    for r in all_rows:
        if r["state"] == "focused":
            agg[(r["date"], r["subject"] or "(not set)", r["topic"] or "")] += r["seconds"]
    sheet(wb, "Subject Time", ["Date", "Subject", "Topic", "Focused minutes"],
          [[d, s, t, round(v / 60, 1)] for (d, s, t), v in sorted(agg.items())], [13, 24, 60, 16])

    # --- Completed
    comp = []
    for d, st in sorted(studies.items()):
        for c in st.get("completed", []):
            comp.append([d, c.get("time", ""), c.get("subject", ""), c.get("item", "")])
    sheet(wb, "Completed", ["Date", "Time", "Subject", "Item"], comp, [13, 11, 24, 80])

    # --- Daily Goals
    grows = []
    focus_by_day = {d: sum(r["seconds"] for r in all_rows if r["date"] == d and r["state"] == "focused") / 3600
                    for d in days}
    for d, g in sorted(goals.items()):
        tgt = g.get("target_hours")
        act = round(focus_by_day.get(d, 0.0), 2)
        items = g.get("items", [])
        if not items and tgt:
            grows.append([d, "(focus target only)", "", "", "", tgt, act, ""])
        for it in items:
            grows.append([d, it["title"], it.get("paper", ""), "Yes" if it.get("done") else "No",
                          it.get("done_time") or "", tgt if tgt else "", act, it.get("carried_from") or ""])
    ws = sheet(wb, "Daily Goals", ["Date", "Planned item", "Paper", "Done", "Completion time", "Focus target (h)",
                                   "Focus actual (h)", "Carried over from"], grows, [13, 78, 16, 8, 16, 16, 16, 16])
    for ri, r in enumerate(grows, 2):
        if r[3] == "Yes":
            ws.cell(row=ri, column=4).fill = GREEN
        elif r[3] == "No":
            ws.cell(row=ri, column=4).fill = RED

    # --- Syllabus Progress
    srows = []
    for p in syl.papers:
        for it in p["items"]:
            pr = prog.get(it["id"])
            srows.append([p["short"], it["title"], KIND_LABEL.get(it["kind"], it["kind"]),
                          "Completed" if pr.get("done") else "Pending", pr.get("date", "") if pr.get("done") else "",
                          pr.get("note", "") if pr.get("done") else ""])
    ws = sheet(wb, "Syllabus Progress", ["Paper", "Item", "Type", "Status", "Completed on", "Note"], srows,
               [18, 84, 12, 12, 14, 14])
    for ri, r in enumerate(srows, 2):
        ws.cell(row=ri, column=4).fill = GREEN if r[3] == "Completed" else RED
    # per-paper % complete summary next to the list
    hdrs = ["Paper", "Chapters done", "Chapters total", "% complete", "Revision done", "Revision total"]
    for i, h in enumerate(hdrs):
        c = ws.cell(row=1, column=8 + i, value=h)
        c.fill, c.font, c.border = HDR_FILL, HDR_FONT, BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(8 + i)].width = [22, 14, 14, 12, 14, 14][i]
    rr = 2
    for p in syl.papers:
        s = paper_stats(syl, prog, p)
        vals = [p["short"] + (" (optional)" if p.get("optional") else ""), s.done, s.total,
                (s.done / s.total) if s.total else 0, s.rev_done, s.rev_total]
        for i, v in enumerate(vals):
            c = ws.cell(row=rr, column=8 + i, value=v)
            c.font, c.border = BODY, BORDER
        ws.cell(row=rr, column=11).number_format = "0%"
        rr += 1
    o = overall_stats(syl, prog)
    for i, v in enumerate(["OVERALL (excl. optional)", o.done, o.total, o.pct / 100, "", ""]):
        c = ws.cell(row=rr, column=8 + i, value=v)
        c.font, c.border = Font(bold=True, name="Segoe UI", size=10), BORDER
    ws.cell(row=rr, column=11).number_format = "0%"

    # --- Session Log
    sheet(wb, "Session Log", ["Date", "Time", "State", "Seconds", "Subject", "Topic"],
          [[r["date"], r["time"], r["state"], r["seconds"], r["subject"], r["topic"]] for r in all_rows],
          [13, 11, 12, 10, 24, 60])

    final = os.path.join(base, EXCEL_NAME)
    pending = os.path.join(base, EXCEL_PENDING)
    tmp = os.path.join(base, "FocusLog.tmp.xlsx")
    try:
        wb.save(tmp)
    except OSError as e:
        return None, f"Excel not saved: {e}"
    try:
        os.replace(tmp, final)
        if os.path.exists(pending):
            try:
                os.remove(pending)
            except OSError:
                pass
        return final, ""
    except PermissionError:
        try:
            os.replace(tmp, pending)
            return pending, f"{EXCEL_NAME} is open in Excel - saved {EXCEL_PENDING}; will retry"
        except OSError:
            return None, f"{EXCEL_NAME} is open in Excel - close it; will retry"

def spoken_duration(secs):
    secs = int(secs)
    h, m = secs // 3600, (secs % 3600) // 60
    if h:
        return f"{h} hour{'s' if h != 1 else ''} {m} minute{'s' if m != 1 else ''}"
    return f"{m} minute{'s' if m != 1 else ''}"


# ======================================================================
#  VOICE: offline neural TTS (Piper), British male. Never blocks the UI.
# ======================================================================
VOICE_NAME = "en_GB-alan-medium"            # Piper fallback voice
VOICE_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/"
KOKORO_VOICE = "bm_george"                  # default: Kokoro-82M, British male
KOKORO_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")


def voices_dir():
    return os.path.join(BASE_DIR, "voices")


def _download(url, dest):
    print(f"Downloading {os.path.basename(dest)} (one time)...")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def ensure_voice_files():
    os.makedirs(voices_dir(), exist_ok=True)
    for ext in (".onnx", ".onnx.json"):
        p = os.path.join(voices_dir(), VOICE_NAME + ext)
        if not os.path.exists(p):
            _download(VOICE_BASE_URL + VOICE_NAME + ext, p)
    return os.path.join(voices_dir(), VOICE_NAME + ".onnx")


def ensure_kokoro_files():
    d = os.path.join(voices_dir(), "kokoro")
    os.makedirs(d, exist_ok=True)
    for f in KOKORO_FILES:
        p = os.path.join(d, f)
        if not os.path.exists(p) or os.path.getsize(p) < 1_000_000:
            _download(KOKORO_BASE_URL + f, p)
    return [os.path.join(d, f) for f in KOKORO_FILES]


WARN_KEYS = ("distracted", "away", "drowsy")


class Voice:
    """Queue + worker thread: synthesize (Kokoro bm_george, else Piper alan) -> WAV -> winsound. Never blocks the UI.
    Lines are cached on disk (voices/cache) so repeats are instant; warning lines are pre-rendered while idle.
    If no engine is available the voice silently disables itself (beeps still work)."""

    def __init__(self, enabled=True, lines=None, settings=None, engine="auto"):
        import queue
        self.enabled = enabled
        self.lines = lines or load_lines()
        self.settings = settings if settings is not None else {}
        self.ctx_fn = None                  # set by the app: returns today's real stats for {placeholders}
        self.engine_pref = engine           # "auto" (Kokoro, then Piper) | "kokoro" | "piper"
        self.engine_name = ""
        self.available = None     # None = not tried yet, True/False after the worker starts
        self.status = "voice: starting" if enabled else "voice: off"
        self.speaking = False
        self.speak_end = 0.0
        self.last_text = ""
        self._q = queue.Queue(maxsize=4)
        self._synth = None
        self._last_key = {}
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # ---- control
    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.stop()
        self._set_status()
        return self.enabled

    def _set_status(self):
        if self.available is False:
            self.status = "voice: unavailable (beeps only)"
        else:
            self.status = f"voice: {'on' if self.enabled else 'off'}" + (f" ({self.engine_name})" if self.engine_name else "")

    def stop(self):
        try:
            while True:
                self._q.get_nowait()
        except Exception:
            pass
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

    # ---- speaking
    def _ctx(self, kw):
        ctx = {}
        if self.ctx_fn is not None:
            try:
                ctx = dict(self.ctx_fn())
            except Exception:
                ctx = {}
        if not ctx:
            ctx = {"name": USER_NAME, "level": 1}
        ctx.update(kw)
        return ctx

    def pool_for(self, key, ctx):
        """Warning states build their pool from the roast level (clean mode replaces every level)."""
        L = self.lines
        if key in WARN_KEYS:
            if self.settings.get("clean_mode"):
                return list(L.get("roast_clean", [])) + list(L.get(key + "_clean", []))
            lvl = int(ctx.get("level", 1))
            if lvl >= 3:
                return list(L.get("roast_3", []))
            if lvl == 2:
                return list(L.get("roast_2", []))
            return list(L.get("roast_1", [])) + list(L.get(key, []))
        return list(L.get(key, []))

    def pick(self, key, **kw):
        import random
        ctx = self._ctx(kw)
        pool = [l for l in self.pool_for(key, ctx) if line_usable(l, ctx)]
        if not pool:
            return ""
        last = self._last_key.get(key)
        choice = random.choice([o for o in pool if o != last] or pool)
        self._last_key[key] = choice
        return fill(choice, ctx)

    def say_key(self, key, force=False, **kw):
        """Speak a random line from the category. Warning roasts respect the roast on/off setting."""
        if key in WARN_KEYS and not force and not self.settings.get("roast", True):
            return ""
        text = self.pick(key, **kw)
        if text:
            self.say(text, force=force)
        return text

    def say(self, text, force=False):
        self.last_text = text
        if (not self.enabled and not force) or self.available is False:
            return
        try:
            self._q.put_nowait(text)
        except Exception:
            pass  # queue full: drop (we never pile up nagging)

    def is_busy(self):
        return self.speaking or not self._q.empty() or time.time() < self.speak_end

    def wait_idle(self, timeout=10):
        t0 = time.time()
        while (self.speaking or not self._q.empty()) and time.time() - t0 < timeout:
            time.sleep(0.1)

    # ---- synthesis
    def _cache_path(self, text):
        import hashlib
        h = hashlib.sha1(f"{self.engine_name}|{text}".encode("utf-8")).hexdigest()[:20]
        d = os.path.join(voices_dir(), "cache")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{h}.wav")

    def synth_to_wav(self, text, path):
        import wave
        if self.engine_name.startswith("kokoro"):
            samples, sr = self._synth.create(text, voice=KOKORO_VOICE, speed=1.0, lang="en-gb")
            data = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(data.tobytes())
        else:
            with wave.open(path, "wb") as w:
                self._synth.synthesize_wav(text, w)

    def _load(self):
        order = {"kokoro": ["kokoro"], "piper": ["piper"]}.get(self.engine_pref, ["kokoro", "piper"])
        for eng in order:
            try:
                if eng == "kokoro":
                    from kokoro_onnx import Kokoro
                    model, vbin = ensure_kokoro_files()
                    self._synth = Kokoro(model, vbin)
                    self.engine_name = f"kokoro {KOKORO_VOICE}"
                else:
                    from piper import PiperVoice
                    self._synth = PiperVoice.load(ensure_voice_files())
                    self.engine_name = f"piper {VOICE_NAME}"
                self.available = True
                self._set_status()
                return
            except Exception as e:  # noqa
                print(f"Voice engine {eng} unavailable:", repr(e)[:160])
        self.available = False
        self._set_status()

    def _play(self, wav):
        if winsound is not None:
            winsound.PlaySound(wav, winsound.SND_FILENAME)   # blocks only this worker thread
        else:
            time.sleep(0.5)

    def _prewarm_texts(self):
        out = []
        try:
            out = [t.format(name=USER_NAME) for t in COMMAND_ACKS]    # short command replies first
        except NameError:
            pass
        static = {"name": USER_NAME}
        for k in ("returned", "goal_done", "greeting", "motivate", "streak_25", "streak_50", "all_goals",
                  "roast_clean", "roast_1", "distracted", "away", "drowsy", "distracted_clean"):
            for t in self.lines.get(k, []):
                if not _STAT_RE.findall(t.replace("{name}", "")):          # only lines with no live stats
                    out.append(fill(t, static))
        return out[:60]

    def _worker(self):
        import queue
        self._load()
        if not self.available:
            return
        todo = self._prewarm_texts() if self.engine_name.startswith("kokoro") else []
        t_start = time.time()
        while True:
            try:
                text = self._q.get(timeout=1.0)
            except queue.Empty:
                # idle: slowly pre-render the common lines (a few seconds each on a slow CPU) so they play instantly
                if todo and time.time() - t_start > 20:
                    t = todo.pop(0)
                    p = self._cache_path(t)
                    if not os.path.exists(p):
                        try:
                            self.synth_to_wav(t, p)
                        except Exception:
                            pass
                continue
            try:
                self.speaking = True
                p = self._cache_path(text)
                if not os.path.exists(p):
                    self.synth_to_wav(text, p)
                self._play(p)
            except Exception as e:  # noqa
                print("Voice error:", repr(e)[:120])
            finally:
                self.speaking = False
                self.speak_end = time.time() + 0.7     # tail so the mic does not hear our own voice


# ======================================================================
#  ENGINE: decides focused / distracted / drowsy / away each frame
# ======================================================================
WARN_STATES = ("distracted", "away", "drowsy")


class Engine:
    def __init__(self, logger=None, start=None):
        now = start if start is not None else time.time()
        self.logger = logger
        self.subject = ""
        self.topic = ""
        self.sensitivity = DEFAULT_SENSITIVITY
        self.set_sensitivity(DEFAULT_SENSITIVITY)
        self.recalibrate(now)
        self.last_tick = now
        self.last_good = now
        self.session_focus = 0.0
        self.session_total = 0.0
        self.totals = defaultdict(float)
        self.timeline, self._tl_acc = [], 0.0
        self.bucket_state, self.bucket_secs, self.bucket_key = None, 0.0, ("", "")
        self.paused = False
        self.warn_since = None
        self.warn_count = 0          # warnings raised this run
        self.streak_secs = 0.0       # unbroken focused seconds (resets on any warning / pause)
        self.status = SimpleNamespace(state="calibrating", reason="Calibrating", warning=False, metrics=None,
                                      calib=0.0, paused=False)
        self.status.calib_msg = ""

    def set_sensitivity(self, name):
        if name not in SENSITIVITY:
            name = DEFAULT_SENSITIVITY
        self.sensitivity = name
        p = SENSITIVITY[name]
        self.yaw_limit, self.up_limit, self.grace = p["yaw"], p["up"], p["grace"]

    def recalibrate(self, now=None):
        self.ema, self.calib_msg = None, ""
        self.calib, self.base = [], None
        self.closed_since, self.closed_mode = None, None
        self.last_seen_down, self.last_seen_yaw_big = False, False
        self.ear_closed = 0.15

    def set_paused(self, p, now=None):
        self.paused = p
        if not p:
            self.last_good = now if now is not None else time.time()
            self.last_tick = self.last_good

    def step(self, now, pose):
        """pose = (pitch, yaw, ear) raw from measure(), or None if no face."""
        dt_s = min(max(now - self.last_tick, 0.0), 2.0)
        self.last_tick = now
        raw, reason, metrics = "away", "Not at desk", None
        if pose is not None:
            pitch, yaw, ear = pose[0], pose[1], pose[2]
            gx, gy = (pose[3], pose[4]) if len(pose) >= 5 else (0.5, 0.0)
            # smoothing: short EMA so it reacts within a fraction of a second but ignores single-frame jitter
            if self.ema is None:
                self.ema = [pitch, yaw, gx, gy, ear]
            else:
                a = 1.0 - math.exp(-max(dt_s, 0.01) / EMA_TAU_SECONDS)
                for i, v in enumerate((pitch, yaw, gx, gy)):
                    self.ema[i] += a * (v - self.ema[i])
                self.ema[4] += min(1.0, 2 * a) * (ear - self.ema[4])
            pitch, yaw, gx, gy, ear = self.ema
            if self.base is None:
                self.calib.append((pose[0], pose[1], pose[2], gx, gy))
                if len(self.calib) >= 45:
                    arr = np.array(self.calib)
                    med = np.median(arr, axis=0)
                    if abs(med[1]) > CALIB_MAX_YAW or abs(med[0]) > CALIB_MAX_PITCH or np.std(arr[:, 1]) > 8:
                        # you were already turned away / moving: don't bake that in as "normal"
                        self.calib = []
                        self.calib_msg = "Calibration rejected - face the screen and keep still"
                    else:
                        self.base = med
                        self.calib_msg = ""
                        self.ear_closed = max(0.10, EAR_CLOSED_FACTOR * float(med[2]))
            gaze_yaw = gaze_pitch = 0.0
            if self.base is not None:
                pitch, yaw = pitch - self.base[0], yaw - self.base[1]
                if ear >= self.ear_closed:      # iris landmarks are meaningless with the eyes shut
                    gaze_yaw = (gx - self.base[3]) * GAZE_DEG_PER_RATIO
                    gaze_pitch = -(gy - self.base[4]) * GAZE_V_DEG_PER_UNIT
            else:
                pitch, yaw = 0.0, 0.0
            total_yaw, total_pitch = yaw + gaze_yaw, pitch + gaze_pitch
            yl, ul = self.yaw_limit, self.up_limit
            head_down = pitch < -HEAD_DOWN_DEG
            # reading/writing makes eyes look half-closed to the camera, so while the head is down
            # only a really shut eye (well below the normal 'closed' level) counts
            closed = ear < (self.ear_closed * DOWN_EAR_STRICT if head_down else self.ear_closed)
            mode = "down" if head_down else "level"
            if closed:
                if self.closed_since is None or mode != self.closed_mode:
                    self.closed_since, self.closed_mode = now, mode
            else:
                self.closed_since = None
            closed_for = now - self.closed_since if self.closed_since else 0
            self.last_seen_down = head_down
            self.last_seen_yaw_big = abs(total_yaw) > yl * 0.7
            metrics = (pitch, yaw, ear, gaze_yaw, gaze_pitch, total_yaw, total_pitch)
            raw, reason = "focused", ""
            if not head_down and closed and closed_for > CLOSED_LEVEL_SECONDS:
                raw, reason = "drowsy", "Eyes closed"
            elif pitch < -DROOP_PITCH_DEG and closed and closed_for > CLOSED_DROOP_SECONDS:
                raw, reason = "drowsy", "Head drooping, eyes closed"
            elif abs(total_yaw) > yl or abs(yaw) > yl * HEAD_YAW_ALONE_FACTOR:
                raw, reason = "distracted", ("Head turned away" if abs(yaw) > yl * 0.8 else "Eyes looking sideways")
            elif total_pitch > ul or pitch > ul + 10:
                raw, reason = "distracted", "Looking up / away"
            elif pitch < -PITCH_DOWN_LIMIT_DEG:
                raw, reason = "distracted", "Head too far down"
            if self.base is None:
                raw, reason = "calibrating", self.calib_msg or "Calibrating"
        else:
            self.closed_since = None
            if self.last_seen_yaw_big:
                reason = "Head turned away"

        if raw in ("focused", "calibrating"):
            self.last_good = now
            state = raw
        elif raw == "drowsy":
            state = raw   # the eyes-closed timer already acts as its grace period
        else:
            grace = AWAY_GRACE_DOWN_SECONDS if (raw == "away" and self.last_seen_down) else self.grace
            state = "focused" if now - self.last_good < grace else raw
            if state == "focused":
                reason = ""
        if self.paused:
            state, reason = "paused", "Paused"

        if not self.paused:
            self.session_total += dt_s
            self.totals[state] += dt_s
            if state in ("focused", "calibrating"):
                self.session_focus += dt_s
            if state == "focused":
                self.streak_secs += dt_s
            elif state in WARN_STATES:
                self.streak_secs = 0.0
        elif self.paused:
            self.streak_secs = 0.0
        self._tl_acc += dt_s
        while self._tl_acc >= 1.0:
            self.timeline.append(state)
            self._tl_acc -= 1.0
        self.timeline = self.timeline[-300:]

        # one log row per ~10 s of the same state / subject
        log_state = "focused" if state == "calibrating" else state
        key = (self.subject, self.topic)
        if log_state != self.bucket_state or self.bucket_secs >= 10 or key != self.bucket_key:
            self._flush_bucket()
            self.bucket_state, self.bucket_secs, self.bucket_key = log_state, 0.0, key
        self.bucket_secs += dt_s

        warning = state in WARN_STATES
        if warning and self.warn_since is None:
            self.warn_since = now
            self.warn_count += 1
        if not warning:
            self.warn_since = None if state != "paused" else self.warn_since
        self.status = SimpleNamespace(state=state, reason=reason, warning=warning, metrics=metrics, paused=self.paused,
                                      calib=min(1.0, len(self.calib) / 45.0) if self.base is None else 1.0)
        self.status.calib_msg = self.calib_msg
        return self.status

    def _flush_bucket(self):
        if self.bucket_state and self.bucket_state != "paused" and self.bucket_secs > 0 and self.logger:
            self.logger.write(self.bucket_state, self.bucket_secs, self.bucket_key[0], self.bucket_key[1])

    def close(self):
        self._flush_bucket()
        self.bucket_state, self.bucket_secs = None, 0.0


# ======================================================================
#  VOICE COMMANDS: offline speech recognition (Vosk) with a "Jarvis" wake word
# ======================================================================
VOSK_MODEL_NAME = "vosk-model-small-en-in-0.4"
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/" + VOSK_MODEL_NAME + ".zip"
WAKE_WORD = "jarvis"
WAKE_VARIANTS = {"jarvis", "jarvas", "jervis", "service", "travis", "davis", "jarvice", "jarvus", "harvis",
                 "charvis", "jarves", "jarvs", "gervais", "jarvi"}
WAKE_WINDOW_SECONDS = 8.0

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}
NUMBER_WORDS = list(_UNITS) + list(_TENS) + ["hundred", "oh"]
# words Vosk / accents turn number words into - applied ONLY right after "chapter"
NUM_HOMOPHONES = {   # what Vosk / Indian-English speech turns number words into - used only after "chapter" / in number mode
    "for": "four", "fore": "four", "far": "four", "floor": "four", "four's": "four", "fur": "four", "fort": "four",
    "port": "four", "board": "four", "pour": "four", "foor": "four", "phor": "four", "forth": "four", "fo": "four",
    "to": "two", "too": "two", "tu": "two", "do": "two", "won": "one", "wan": "one", "van": "one",
    "tree": "three", "free": "three", "thee": "three", "ate": "eight", "sicks": "six", "sex": "six", "sick": "six",
    "fife": "five", "fire": "five", "nine's": "nine", "nein": "nine", "tin": "ten", "tan": "ten",
    "heaven": "seven"}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
            "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
            "twentieth": 20, "thirtieth": 30, "fortieth": 40}
# teens / -ty are easy to confuse with the single digit ("forty" for "four"): if the number is out of range, try these
PHONETIC_ALTS = {40: [4, 14], 14: [4, 40], 30: [3, 13], 13: [3, 30], 50: [5, 15], 15: [5, 50], 60: [6, 16],
                 16: [6, 60], 20: [2, 12], 12: [2, 20], 17: [7], 18: [8], 19: [9], 11: [1], 10: [1]}
NUMBER_WINDOW_SECONDS = 12.0
CANCEL_WORDS = {"cancel", "never", "mind", "stop", "no", "nothing", "forget"}
CHAPTER_WORDS = {"chapter", "chapters", "captor", "chap", "chaptor", "chapped", "capture", "chapter's"}
STRONG_VERBS = {"start", "starting", "started", "study", "studying", "learn", "learning", "begin", "beginning",
                "switch", "switching"}
WEAK_VERBS = {"now", "open", "read", "reading"}
ASR_FIXES = {"evaluation": "valuation", "evaluations": "valuation", "violation": "valuation",
             "validation": "valuation", "valuations": "valuation", "valuation's": "valuation",
             "taxes": "tax", "audits": "audit"}
STOPWORDS = {"the", "a", "an", "of", "to", "and", "on", "my", "me", "i", "am", "please", "for", "in", "at", "it",
             "lets", "let's", "let", "is", "go", "going", "up", "with", "now", "from", "about", "new", "next", "some",
             "number", "ch", "chapter", "chapters", "set", "paper", "subject", "topic", "of", "uh", "um", "hey", "ok",
             "okay", "then", "stop", "star", "starts", "stud"}

PAPER_WORDS = [   # (spoken phrase, paper id); longest phrases are matched first
    ("financial reporting", "FR"), ("financial reports", "FR"), ("financial report", "FR"), ("reporting", "FR"),
    ("fr", "FR"), ("ef ar", "FR"), ("ef are", "FR"), ("f are", "FR"), ("ef r", "FR"),
    ("advanced financial management", "AFM"), ("strategic financial management", "AFM"), ("advanced financial", "AFM"),
    ("strategic financial", "AFM"), ("financial management", "AFM"), ("afm", "AFM"), ("sfm", "AFM"),
    ("advanced auditing", "AUDIT"), ("auditing", "AUDIT"), ("audit", "AUDIT"), ("assurance", "AUDIT"),
    ("international taxation", "DT"), ("direct taxes", "DT"), ("direct tax", "DT"), ("income tax", "DT"),
    ("direct", "DT"), ("dt", "DT"), ("taxation", "DT"), ("tax", "DT"),
    ("indirect taxes", "IDT"), ("indirect tax", "IDT"), ("indirect", "IDT"), ("idt", "IDT"), ("gst", "IDT"),
    ("customs", "IDT"),
    ("integrated business solutions", "IBS"), ("integrated business", "IBS"), ("integrated", "IBS"),
    ("case studies", "IBS"), ("case study", "IBS"), ("ibs", "IBS"),
    ("corporate and economic laws", "SPOM-A"), ("corporate laws", "SPOM-A"), ("corporate law", "SPOM-A"),
    ("economic laws", "SPOM-A"), ("economic law", "SPOM-A"), ("company law", "SPOM-A"), ("spom a", "SPOM-A"),
    ("set a", "SPOM-A"), ("laws", "SPOM-A"), ("law", "SPOM-A"), ("cel", "SPOM-A"),
    ("strategic cost and performance management", "SPOM-B"), ("performance management", "SPOM-B"),
    ("strategic cost", "SPOM-B"), ("costing", "SPOM-B"), ("spom b", "SPOM-B"), ("set b", "SPOM-B"),
    ("scpm", "SPOM-B"), ("cost", "SPOM-B"),
    ("valuation", "SPOM-C-VAL"), ("spom c", "SPOM-C-VAL"), ("set c", "SPOM-C-VAL"),
    ("digital ecosystem", "SPOM-D-DEC"), ("digital", "SPOM-D-DEC"), ("ecosystem", "SPOM-D-DEC"),
    ("spom d", "SPOM-D-DEC"), ("set d", "SPOM-D-DEC"), ("dec", "SPOM-D-DEC"),
]
_PAPER_PHRASES = sorted(((tuple(p.split()), pid) for p, pid in PAPER_WORDS), key=lambda x: -len(x[0]))
_PAPER_SINGLE = {p[0]: pid for p, pid in _PAPER_PHRASES if len(p) == 1}

# topics that are not chapter titles but live inside a chapter (Ind AS numbers etc.) -> syllabus item id
TOPIC_ALIASES = [
    (("ind", "as", "116"), "FR-06"), (("ind", "as", "16"), "FR-06"), (("ind", "as", "36"), "FR-06"),
    (("ind", "as", "38"), "FR-06"), (("ind", "as", "2"), "FR-06"), (("ind", "as", "40"), "FR-06"),
    (("ind", "as", "105"), "FR-06"), (("lease",), "FR-06"), (("leases",), "FR-06"), (("leasing",), "FR-06"),
    (("ind", "as", "37"), "FR-08"), (("ind", "as", "19"), "FR-08"), (("ind", "as", "115"), "FR-05"),
    (("revenue",), "FR-05"), (("ind", "as", "103"), "FR-12"), (("ind", "as", "101"), "FR-14"),
    (("ind", "as", "110"), "FR-13"), (("ind", "as", "28"), "FR-13"), (("ind", "as", "109"), "FR-11"),
    (("ind", "as", "32"), "FR-11"), (("ind", "as", "1"), "FR-03"), (("ind", "as", "8"), "FR-04"),
    (("ind", "as", "12"), "FR-09"), (("ind", "as", "21"), "FR-09"), (("ind", "as", "33"), "FR-09"),
]

CMD_PHRASES = [
    "stop listening", "go to sleep", "mic off", "status", "how long have i focused today", "how am i doing",
    "what is next", "what's next", "what next", "next goal", "roast me", "motivate me", "report", "end the day",
    "roast off", "roast on", "clean mode on", "clean mode off", "voice on", "voice off", "be quiet", "stop talking",
    "mute", "unmute", "beep on", "beep off", "pause", "resume", "continue", "recalibrate", "calibrate",
    "start studying", "study", "begin", "switch to", "mark it complete", "mark complete", "mark chapter complete",
    "mark done", "i have finished", "add goal", "add to today", "plan", "chapter", "today", "sensitivity low",
    "sensitivity normal", "sensitivity strict", "on", "off", "the", "a", "it", "is", "to", "and", "of", "me", "i", "have",
    "mode", "clean", "paper", "number",
]

COMMAND_ACKS = ["Tracking paused.", "Resuming. Back to the books.", "Recalibrating. Sit as you normally study.",
                "Beep muted.", "Beep restored.", "Voice online.", "Roasts enabled. Brace yourself.",
                "Roasts disabled. How dull.", "Clean mode on. I shall be polite.", "Clean mode off.",
                "Which chapter, sir?", "Cancelled.", "Sorry {name}, I did not catch that.",
                "Which chapter, {name}? Say, for example, mark chapter five complete."]

# ---------------------------------------------------------------- syllabus registry (chapter-title matching)
_TOPICS = []          # {"id", "pid", "tokens", "kind"}
_TITLE_DROP = {"ch", "the", "of", "and", "to", "in", "on", "for", "a", "an", "with", "by", "under", "from", "as", "&"}


def _title_tokens(title):
    toks = re.findall(r"[a-z0-9]+", title.lower())
    if toks and toks[0] == "ch" and len(toks) > 1 and toks[1].isdigit():
        toks = toks[2:]
    return [t for t in toks if t not in _TITLE_DROP]


def register_syllabus(syl):
    """Give the command parser the chapter titles (a Syllabus object or its dict)."""
    papers = getattr(syl, "papers", None) or (syl.get("papers") if isinstance(syl, dict) else [])
    _TOPICS.clear()
    for p in papers:
        for it in p.get("items", []):
            if it.get("kind") in ("chapter", "case"):
                _TOPICS.append({"id": it["id"], "pid": p["id"], "tokens": _title_tokens(it["title"]),
                                "kind": it.get("kind")})


# ---------------------------------------------------------------- tokens / numbers
def _norm_tokens(text):
    toks = re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()
    out, run = [], []

    def flush():
        nonlocal run
        out.append("".join(run)) if len(run) >= 2 else out.extend(run)
        run = []
    for t in toks:
        if len(t) == 1 and t.isalpha():
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    # "in as" / "and as" / "indian as" -> "ind as" (Vosk has no 'ind')
    res, i = [], 0
    while i < len(out):
        if out[i] in ("in", "and", "india", "indian", "ind", "end") and i + 1 < len(out) and out[i + 1] == "as":
            res.extend(["ind", "as"])
            i += 2
        else:
            res.append(out[i])
            i += 1
    return res


def _is_numtok(t):
    return t in _UNITS or t in _TENS or t == "hundred" or t.isdigit()


def _interpret_run(run):
    if len(run) >= 2 and all((t in _UNITS and _UNITS[t] < 10) or (t.isdigit() and len(t) == 1) for t in run):
        return ["".join(str(_UNITS[t]) if t in _UNITS else t for t in run)]          # "one one six" -> "116"
    out, i = [], 0
    while i < len(run):
        t = run[i]
        if t.isdigit():
            out.append(t)
        elif t in _TENS:
            v = _TENS[t]
            if i + 1 < len(run) and run[i + 1] in _UNITS and 1 <= _UNITS[run[i + 1]] <= 9:
                v += _UNITS[run[i + 1]]
                i += 1
            out.append(str(v))
        elif t in _UNITS:
            v = _UNITS[t]
            if i + 1 < len(run) and run[i + 1] == "hundred":
                v *= 100
                i += 1
                if i + 1 < len(run) and run[i + 1] in _TENS:
                    v += _TENS[run[i + 1]]
                    i += 1
                    if i + 1 < len(run) and run[i + 1] in _UNITS and 1 <= _UNITS[run[i + 1]] <= 9:
                        v += _UNITS[run[i + 1]]
                        i += 1
                elif i + 1 < len(run) and run[i + 1] in _UNITS:
                    v += _UNITS[run[i + 1]]
                    i += 1
            out.append(str(v))
        i += 1
    return out


def merge_numbers(tokens):
    """['ind','as','one','one','six'] -> ['ind','as','116'];  ['twenty','one'] -> ['21']"""
    out, i = [], 0
    while i < len(tokens):
        if _is_numtok(tokens[i]):
            j = i
            while j < len(tokens) and _is_numtok(tokens[j]):
                j += 1
            out.extend(_interpret_run(tokens[i:j]))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return out


def parse_number(tokens, start=0):
    """First number found at/after start: returns (value, index_after) or (None, start)."""
    for i in range(start, len(tokens)):
        m = merge_numbers(tokens[i:i + 3])
        if m and m[0].isdigit():
            return int(m[0]), i + 1
    return None, start


def _fix_tokens(tokens):
    return [ASR_FIXES.get(t, t) for t in tokens]


def closest_number(tok):
    """Phonetic-ish fallback: the number word closest to a mis-heard token (None if nothing is close enough)."""
    import difflib
    if tok in NUM_HOMOPHONES:
        tok = NUM_HOMOPHONES[tok]
    if tok in _UNITS or tok in _TENS:
        return tok
    if tok in ORDINALS:
        return None
    if tok in ("done", "complete", "completed", "finished", "tick", "ticked", "none", "gone", "line", "mine", "wine"):
        return None
    m = difflib.get_close_matches(tok, [w for w in list(_UNITS) + list(_TENS) if len(w) > 2], n=1, cutoff=0.8)
    return m[0] if m else None


def chapter_number(tokens):
    """Number for 'chapter four' / 'chapter number four' / 'fourth chapter' / 'chap for' (digits or words,
    homophones like for/far/floor/board accepted, close-sounding word as a last resort)."""
    for i, t in enumerate(tokens):
        if t in CHAPTER_WORDS:
            if i > 0 and tokens[i - 1] in ORDINALS:
                return ORDINALS[tokens[i - 1]]
            win = list(tokens[i + 1:i + 4])
            while win and win[0] in ("number", "no", "is", "num"):
                win = win[1:]
            win = [NUM_HOMOPHONES.get(x, x) for x in win]
            if win and win[0] in ORDINALS:
                return ORDINALS[win[0]]
            m = merge_numbers(win)
            if m and m[0].isdigit():
                return int(m[0])
            if win and win[0] not in STOPWORDS and not win[0].isdigit():
                c = closest_number(win[0])         # e.g. 'chapter fore' / 'chapter fourr'
                if c:
                    mm = merge_numbers([c])
                    if mm and mm[0].isdigit():
                        return int(mm[0])
    return None


def resolve_chapter(n, max_n):
    """n as heard -> a chapter that exists (forty -> four when the paper only has 6 chapters)."""
    if n is None:
        return None
    if 1 <= n <= max_n:
        return n
    for alt in PHONETIC_ALTS.get(n, []):
        if 1 <= alt <= max_n:
            return alt
    return None


def parse_number_utterance(text):
    """Follow-up answer to 'Which chapter?': an int, 'cancel', or None."""
    toks = _norm_tokens(text)
    if any(t in CANCEL_WORDS for t in toks) and not any(_is_numtok(t) for t in toks):
        return "cancel"
    toks = [t for t in toks if t not in ("chapter", "chapters", "number", "chap", "the", "is", "no", "num")]
    for i, t in enumerate(toks):
        if t in ORDINALS:
            return ORDINALS[t]
    toks = [NUM_HOMOPHONES.get(t, t) for t in toks]
    m = merge_numbers(toks)
    for t in m:
        if t.isdigit():
            return int(t)
    for t in toks:
        c = closest_number(t)
        if c:
            mm = merge_numbers([c])
            if mm and mm[0].isdigit():
                return int(mm[0])
    return None


# ---------------------------------------------------------------- paper aliases
def find_papers(tokens):
    """[(paper_id, start, end)] non-overlapping alias hits, in spoken order."""
    used = [False] * len(tokens)
    hits = []
    for phrase, pid in _PAPER_PHRASES:
        n = len(phrase)
        for i in range(0, len(tokens) - n + 1):
            if tuple(tokens[i:i + n]) == phrase and not any(used[i:i + n]):
                for k in range(i, i + n):
                    used[k] = True
                hits.append((pid, i, i + n))
    hits.sort(key=lambda h: h[1])
    return hits


def find_paper(text):
    toks = _fix_tokens(_norm_tokens(text))
    hits = find_papers(toks)
    if hits:
        return hits[0][0]
    import difflib
    keys = [p for p in _PAPER_SINGLE if len(p) > 4]
    for t in toks:
        m = difflib.get_close_matches(t, keys, n=1, cutoff=0.84)
        if m:
            return _PAPER_SINGLE[m[0]]
    return None


def has_wake(tokens):
    return wake_index(tokens) >= 0


WEAK_WAKE = {"service", "travis", "davis", "job", "jobs", "charge", "charged", "harvest", "jar", "jab", "javis"}
# real words / typical mis-hearings of "Jarvis" in quiet speech ('job is start studying...'): only accepted as the
# first word (or right after "hey/ok")


def wake_index(tokens):
    import difflib
    for i, t in enumerate(tokens[:3]):
        if t in WEAK_WAKE:
            if i == 0 or (i == 1 and tokens[0] in ("hey", "ok", "okay", "hi", "hello")):
                return i
            continue
        if t in WAKE_VARIANTS or difflib.SequenceMatcher(None, t, WAKE_WORD).ratio() >= 0.8:
            return i
    return -1


def soft_wake_split(tokens):
    """The wake word was swallowed or garbled ('job is start studying audit'): if 1-3 junk words are followed by an
    unmistakable start-study / mark-complete / add-goal command, treat the junk as the wake word. Returns k or -1."""
    known = STRONG_VERBS | WEAK_VERBS | CHAPTER_WORDS | set(NUMBER_WORDS) | set(_PAPER_SINGLE) | {"mark", "add"}
    for k in (1, 2, 3):
        if k >= len(tokens):
            break
        prefix, rest = tokens[:k], tokens[k:]
        if any(t in known or t.isdigit() for t in prefix):
            break
        if all(t in STOPWORDS for t in prefix):
            continue
        if rest[0] in STRONG_VERBS or rest[0] in ("mark", "add"):
            intent, _ = parse_command(" ".join(rest))
            if intent in ("start_study", "mark_complete", "add_goal"):
                return k
    return -1


def strip_wake(tokens):
    i = wake_index(tokens)
    return tokens[i + 1:] if i >= 0 else tokens


# ---------------------------------------------------------------- chapter-title matching
def _stem(t):
    return t[:-1] if len(t) > 4 and t.endswith("s") else t


def _tok_score(q, title_tokens):
    import difflib
    if q.isdigit():
        return 1.0 if q in title_tokens else 0.0
    best = 0.0
    for t in title_tokens:
        if q == t or _stem(q) == _stem(t):
            return 1.0
        if len(q) >= 4 and len(t) >= 4 and not t.isdigit():
            r = difflib.SequenceMatcher(None, q, t).ratio()
            if r >= 0.82:
                best = max(best, r)
    return best


def _best_topic(qtoks, restrict=None, need_all=False):
    qtoks = [q for q in qtoks if q not in STOPWORDS]
    if not qtoks or not _TOPICS:
        return None
    best, best_key = None, None
    for it in _TOPICS:
        if restrict and it["pid"] != restrict:
            continue
        tt = it["tokens"]
        if not tt:
            continue
        sc = [_tok_score(q, tt) for q in qtoks]
        matched = sum(1 for s in sc if s > 0)
        qscore = sum(sc) / len(qtoks)
        if matched == 0 or not any(s > 0 and len(q) >= 4 or (s > 0 and q.isdigit()) for q, s in zip(qtoks, sc)):
            continue
        if need_all or len(qtoks) <= 2:
            if matched < len(qtoks):
                continue
        elif qscore < 0.66:
            continue
        cover = sum(1 for t in tt if any(_tok_score(q, [t]) > 0 for q in qtoks)) / len(tt)
        key = (qscore * 0.75 + cover * 0.25, -len(tt))
        if best_key is None or key > best_key:
            best, best_key = it, key
    return best


def find_topic(qtoks, restrict=None):
    """Item for 'transfer pricing' / 'ind as 116' / 'valuation standards' style keywords."""
    toks = merge_numbers(_fix_tokens(qtoks))
    for phrase, item_id in TOPIC_ALIASES:
        n = len(phrase)
        for i in range(0, len(toks) - n + 1):
            if tuple(toks[i:i + n]) == phrase:
                it = next((x for x in _TOPICS if x["id"] == item_id), None)
                if it and (not restrict or it["pid"] == restrict):
                    return it
    return _best_topic(toks, restrict)


def parse_study(text):
    """-> (intent, args) for a 'start studying ...' style phrase, or (None, {}).
    args: paper (id or None), chapter (number or None), item (syllabus item id or None)."""
    toks = _fix_tokens(_norm_tokens(text))
    hits = find_papers(toks)
    pid = hits[0][0] if hits else None
    n = chapter_number(toks)
    if n is not None:
        return "start_study", {"paper": pid, "chapter": n, "item": None}
    if any(t in CHAPTER_WORDS for t in toks):          # "start studying valuation chapter ..." - the number is missing
        return "start_study", {"paper": pid, "chapter": None, "item": None, "need_chapter": True}
    merged = merge_numbers([NUM_HOMOPHONES.get(t, t) if i and toks[i - 1] in CHAPTER_WORDS else t
                            for i, t in enumerate(toks)])
    skip_idx = set()
    # content tokens: no verbs / filler / chapter words; alias tokens removed in 'rest'
    mt_hits = find_papers(merged)
    for _, s, e in mt_hits:
        skip_idx.update(range(s, e))
    drop = STRONG_VERBS | WEAK_VERBS | STOPWORDS | CHAPTER_WORDS | WAKE_VARIANTS
    full = [t for t in merged if t not in drop]
    rest = [t for i, t in enumerate(merged) if i not in skip_idx and t not in drop]
    if pid and rest and all(t.isdigit() for t in rest) and len(rest) == 1 and int(rest[0]) <= 60:
        return "start_study", {"paper": pid, "chapter": int(rest[0]), "item": None}
    if rest:
        it = None
        if len(full) >= 2:
            it = _best_topic(full, need_all=True)
        if it is None:
            it = find_topic(rest, restrict=pid) if pid else find_topic(rest)
        if it is None and pid:
            it = find_topic(full)           # alias word may itself be part of the title
            if it is not None and it["pid"] != pid:
                it = None
        if it is not None:
            return "start_study", {"paper": it["pid"], "chapter": None, "item": it["id"]}
    if pid and rest:                    # a paper plus words we could not place ("c which"): ask for the chapter
        return "start_study", {"paper": pid, "chapter": None, "item": None, "need_chapter": True}
    if pid:
        return "start_study", {"paper": pid, "chapter": None, "item": None}
    return None, {}


# ---------------------------------------------------------------- command grammar
def parse_command(text):
    """Pure function: spoken text (without the wake word) -> (intent, args) or (None, {}).
    Intents: stop_listening, status, whats_next, roast_me, motivate, report, roast_on/off, clean_on/off, voice_on/off,
    mute, unmute, pause, resume, recalibrate, start_study, mark_complete, add_goal, sensitivity."""
    toks = _fix_tokens(_norm_tokens(text))
    s = " " + " ".join(toks) + " "
    has = lambda *ws: any(f" {w} " in s for w in ws)
    on = has("on", "enable", "enabled")
    off = has("off", "disable", "disabled")
    finishing = has("complete", "completed", "done", "finished", "tick")
    if has("stop listening", "go to sleep", "stop the mic", "mic off", "microphone off"):
        return "stop_listening", {}
    if any(t in STRONG_VERBS for t in toks) and not (finishing and has("mark")):
        intent, args = parse_study(text)
        if intent:
            return intent, args
    if has("roast me", "roast me please", "give me a roast"):
        return "roast_me", {}
    if has("motivate me", "motivation", "motivate"):
        return "motivate", {}
    if has("clean mode", "clean"):
        return ("clean_off" if off and not on else "clean_on"), {}
    if has("roast", "roasts") and (on or off):
        return ("roast_off" if off and not on else "roast_on"), {}
    if has("voice") and (on or off):
        return ("voice_off" if off and not on else "voice_on"), {}
    if has("be quiet", "stop talking", "quiet"):
        return "voice_off", {}
    if has("sensitivity", "strict mode", "normal mode", "low sensitivity"):
        lvl = "Strict" if has("strict") else ("Low" if has("low") else ("Normal" if has("normal") else None))
        if lvl:
            return "sensitivity", {"level": lvl}
    if has("beep") and (on or off):
        return ("mute" if off and not on else "unmute"), {}
    if has("unmute", "un mute", "on mute"):
        return "unmute", {}
    if has("mute"):
        return "mute", {}
    if has("recalibrate", "calibrate", "re calibrate"):
        return "recalibrate", {}
    if has("resume", "continue", "unpause", "un pause"):
        return "resume", {}
    if has("pause", "break"):
        return "pause", {}
    paper = find_paper(text)
    n = chapter_number(toks)
    if has("add", "plan") and (paper or n is not None or has("goal", "goals")):
        return "add_goal", {"paper": paper, "chapter": n}
    if has("mark", "finished", "completed", "complete", "done", "tick") and finishing:
        return "mark_complete", {"paper": paper, "chapter": n}
    if any(t in WEAK_VERBS for t in toks):
        intent, args = parse_study(text)
        if intent:
            return intent, args
    if has("what next", "what is next", "what's next", "whats next", "next goal", "what should i do", "next"):
        return "whats_next", {}
    if has("report", "end the day", "end today", "end day", "end of the day", "end of day", "verdict", "wrap up",
           "wrap it up"):
        return "report", {}
    if has("status", "how long", "how much", "focused today", "how am i doing", "time today", "how many hours"):
        return "status", {}
    if any(t in CHAPTER_WORDS for t in toks):          # "Jarvis, chapter" - the number comes next
        return "start_study", {"paper": paper, "chapter": None, "item": None, "need_chapter": True}
    return None, {}


def vosk_vocabulary(model=None):
    words = {"un", "end", "today", "on", "off", "hundred", "oh", "ind", "as", "in", "and"}
    for ph in CMD_PHRASES + [p for p, _ in PAPER_WORDS] + [WAKE_WORD, "goal", "goals", "complete", "completed", "done",
                                                            "finished", "tick", "add", "mark", "chapter", "study",
                                                            "studying", "start", "begin", "switch", "read", "reading",
                                                            "low", "normal", "strict", "sensitivity", "motivation",
                                                            "enable", "disable", "break", "unpause", "quiet", "next",
                                                            "what", "how", "much", "many", "hours", "verdict", "wrap",
                                                            "up", "stop", "listening", "sleep", "go", "mic", "microphone",
                                                            "roasts", "please", "give", "should", "do", "time",
                                                            "starting", "started", "learn", "learning", "now", "open",
                                                            "switching", "beginning"]:
        words.update(ph.replace("'", " ").split() if "'" not in ph else [ph] + ph.replace("'", " ").split())
    words.update(NUMBER_WORDS)
    words.update(CHAPTER_WORDS)
    words.update(WAKE_VARIANTS)
    words.update(NUM_HOMOPHONES)
    words.update(ASR_FIXES)
    words.update(ORDINALS)
    words.update(CANCEL_WORDS)
    for it in _TOPICS:                       # every chapter-title keyword
        words.update(t for t in it["tokens"] if t.isalpha() and len(t) >= 3)
    for phrase, _ in TOPIC_ALIASES:
        words.update(t for t in phrase if t.isalpha())
    words.update(list("abcdefghijklmnopqrstuvwxyz"))
    words.discard("")
    if model is not None:                      # drop words this model has no pronunciation for
        keep = set()
        for w in words:
            try:
                if model.vosk_model_find_word(w) >= 0:
                    keep.add(w)
            except Exception:
                keep.add(w)
        words = keep
    return sorted(words) + ["[unk]"]


def number_vocabulary(model=None):
    """Tiny grammar for the one-shot 'Which chapter?' follow-up: numbers (+ look-alike words) only - far more accurate."""
    words = set(NUMBER_WORDS) | set(NUM_HOMOPHONES) | set(ORDINALS) | set(CANCEL_WORDS) | {"chapter", "number", "the", "is"}
    words |= {"forty", "fourteen", "four", "for"}
    if model is not None:
        keep = set()
        for w in words:
            try:
                if model.vosk_model_find_word(w) >= 0:
                    keep.add(w)
            except Exception:
                keep.add(w)
        words = keep
    return sorted(words) + ["[unk]"]


def ensure_vosk_model():
    import zipfile
    d = os.path.join(voices_dir(), "vosk")
    model = os.path.join(d, VOSK_MODEL_NAME)
    if not os.path.isdir(model):
        os.makedirs(d, exist_ok=True)
        zp = os.path.join(d, VOSK_MODEL_NAME + ".zip")
        _download(VOSK_MODEL_URL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall(d)
        os.remove(zp)
    return model


# ---------------------------------------------------------------- debug log + auto gain
_vlog_lock = threading.Lock()


def log_voice(kind, text="", intent=None, args=None, note=""):
    """Append one line to focus_logs/voice_log.txt (what was heard, what it meant) for debugging real use."""
    try:
        d = log_dir()
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "voice_log.txt")
        with _vlog_lock:
            if os.path.exists(path) and os.path.getsize(path) > 2_000_000:
                os.replace(path, path + ".1")
            line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {kind:<7} | text={text!r} | intent={intent} | "
                    f"args={json.dumps(args or {}, ensure_ascii=False)}" + (f" | {note}" if note else ""))
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


class AutoGain:
    """Scales int16 chunks so speech peaks land near -6 dBFS (cap x20). Fast attack, slow release."""
    TARGET = 16384.0
    MAX_GAIN = 20.0
    MIN_ENV = 40.0

    def __init__(self):
        self.env = 0.0
        self.gain = 8.0
        self.last_peak = 0

    def process(self, data):
        a = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        if a.size == 0:
            return data
        peak = float(np.max(np.abs(a)))
        self.last_peak = max(self.last_peak, int(peak))
        self.env = max(peak, self.env * 0.985)
        target = min(self.MAX_GAIN, max(1.0, self.TARGET / max(self.env, self.MIN_ENV)))
        if target < self.gain:
            self.gain = target                         # loud: back off immediately (no clipping)
        else:
            self.gain += (target - self.gain) * 0.2    # quiet: ramp up slowly
        return np.clip(a * self.gain, -32768, 32767).astype(np.int16).tobytes()


class VoiceControl:
    """Mic thread + recognizer thread. Posts events to a queue the UI polls; never touches Tk."""

    def __init__(self, voice, enabled=True):
        import queue
        self.voice = voice
        self.enabled = enabled
        try:
            self.wake_required = bool(load_settings().get("wake_required", True))
        except Exception:
            self.wake_required = True
        self.available = None            # None = not tried, True/False
        self.status = "mic: starting" if enabled else "mic: off"
        self.level = 0.0                 # 0..1 mic activity for the HUD (after auto-gain)
        self.awake_until = 0.0
        self.partial = ""
        self.agc = AutoGain()
        self.number_until = 0.0          # >now: the next phrase is an answer to "Which chapter?" (numbers-only grammar)
        self._num_state = False
        self.events = queue.Queue()
        self._audio = queue.Queue(maxsize=60)
        self._stream = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ---- UI-facing
    def set_enabled(self, on):
        self.enabled = on
        if not on:
            self.awake_until = 0.0
            self.level = 0.0
        self._refresh_status()

    def toggle(self):
        self.set_enabled(not self.enabled)
        return self.enabled

    def awake(self):
        return time.time() < self.awake_until

    def expecting_number(self):
        return time.time() < self.number_until

    def expect_number(self, seconds=NUMBER_WINDOW_SECONDS):
        """Listen for just a chapter number (no wake word) for the next few seconds."""
        self.number_until = time.time() + seconds
        self.awake_until = 0.0

    def _refresh_status(self):
        if self.available is False:
            return
        if not self.enabled:
            self.status = "mic: OFF"
        elif self.available and self.expecting_number():
            self.status = "mic: WHICH CHAPTER? say a number"
        elif self.available:
            g = f" (gain x{self.agc.gain:.0f})" if self.agc.gain >= 1.5 else ""
            self.status = ("mic: AWAKE - say a command" if self.awake() else f"mic: listening for '{WAKE_WORD.title()}'") + g
        else:
            self.status = "mic: starting"

    def close(self):
        self._running = False
        self._close_stream()

    # ---- audio plumbing
    def _callback(self, indata, frames, tm, status):
        try:
            self._audio.put_nowait(bytes(indata))
        except Exception:
            pass

    def _open_stream(self):
        import sounddevice as sd
        self._stream = sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16", channels=1,
                                         callback=self._callback)
        self._stream.start()
        try:
            dev = sd.query_devices(sd.default.device[0])["name"]
        except Exception:
            dev = "?"
        log_voice("MIC", note=f"stream opened, device={dev}")

    def _close_stream(self):
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

    def _run(self):
        import queue
        try:
            import vosk
            vosk.SetLogLevel(-1)
            import sounddevice  # noqa: F401
            model = vosk.Model(ensure_vosk_model())
            vocab = vosk_vocabulary(model)
            rec_main = vosk.KaldiRecognizer(model, 16000, json.dumps(vocab))
            rec_num = vosk.KaldiRecognizer(model, 16000, json.dumps(number_vocabulary(model)))
            rec = rec_main
            self.available = True
            log_voice("START", note=f"vosk model loaded, grammar {len(vocab)} words, topics {len(_TOPICS)}")
        except Exception as e:  # noqa
            self.available = False
            self.status = "mic: unavailable (" + type(e).__name__ + ")"
            log_voice("ERROR", note="voice commands disabled: " + repr(e)[:200])
            print("Voice commands disabled:", repr(e)[:160])
            return
        last_data = time.time()
        while self._running:
            if not self.enabled:
                self._close_stream()
                last_data = time.time()
                time.sleep(0.2)
                continue
            if self._stream is None:
                try:
                    self._open_stream()
                except Exception as e:  # noqa
                    self.status = "mic: no microphone (" + type(e).__name__ + ")"
                    if time.time() - getattr(self, "_mic_err_t", 0) > 60:      # do not flood the log while unplugged
                        self._mic_err_t = time.time()
                        log_voice("ERROR", note="no microphone: " + repr(e)[:160])
                    time.sleep(2.0)
                    continue
            try:
                data = self._audio.get(timeout=0.3)
                last_data = time.time()
            except queue.Empty:
                if self._stream is not None and time.time() - last_data > 4.0:      # mic unplugged / device went away
                    log_voice("ERROR", note="no audio for 4 s - reopening the microphone")
                    self.status = "mic: reconnecting"
                    self._close_stream()
                    try:                                  # re-scan audio devices (a replugged USB mic gets a new id)
                        import sounddevice as sd
                        sd._terminate()
                        sd._initialize()
                    except Exception:
                        pass
                    last_data = time.time()
                continue
            # which recogniser: numbers-only right after "Jarvis, ... chapter" (answer to "Which chapter?")
            want_num = time.time() < self.number_until
            if want_num != self._num_state:
                self._num_state = want_num
                rec = rec_num if want_num else rec_main
                rec.Reset()
                self.partial = ""
                if not want_num:
                    self.events.put(("number_timeout", "", None, None))
            # do not listen to our own voice (+ a short tail after it)
            if self.voice is not None and self.voice.is_busy():
                rec.Reset()
                self.partial = ""
                try:
                    while True:
                        self._audio.get_nowait()
                except queue.Empty:
                    pass
                continue
            data = self.agc.process(data)
            a = np.frombuffer(data, dtype=np.int16)
            lvl = float(np.sqrt(np.mean(a.astype(np.float32) ** 2))) / 5000.0 if len(a) else 0.0
            self.level = max(self.level * 0.6, min(1.0, lvl))
            if rec.AcceptWaveform(data):
                text = (json.loads(rec.Result()).get("text") or "").strip()
                self.partial = ""
                note = f"rawpeak={self.agc.last_peak} gain=x{self.agc.gain:.1f}"
                self.agc.last_peak = 0
                if text and text != "[unk]":
                    if self._num_state:
                        self._handle_number(text, note)
                    else:
                        self._handle(text, note)
                elif text:
                    log_voice("NOISE", text, note=note)
            else:
                part = (json.loads(rec.PartialResult()).get("partial") or "")
                self.partial = part
                if not self._num_state and has_wake(_norm_tokens(part)):
                    self.awake_until = max(self.awake_until, time.time() + WAKE_WINDOW_SECONDS)
            self._refresh_status()
        self._close_stream()

    def _handle_number(self, text, note=""):
        res = parse_number_utterance(text)
        if res == "cancel":
            self.number_until = 0.0
            log_voice("CANCEL", text, note=note)
            self.events.put(("cancel", text, None, None))
        elif isinstance(res, int):
            self.number_until = 0.0
            log_voice("NUMBER", text, "chapter_number", {"n": res}, note)
            self.events.put(("number", text, "chapter_number", {"n": res}))
        else:
            log_voice("NOISE", text, note="not a number " + note)
            self.events.put(("heard", text, None, None))

    def _handle(self, text, note=""):
        toks = _norm_tokens(text)
        now = time.time()
        wi = wake_index(toks)
        rest = None
        if wi >= 0:
            rest = toks[wi + 1:]
        else:
            k = soft_wake_split(toks)
            if k >= 0:
                rest = toks[k:]
                note = (note + " soft-wake(prefix=" + " ".join(toks[:k]) + ")").strip()
        if rest is not None:
            self.awake_until = now + WAKE_WINDOW_SECONDS
        elif now < self.awake_until:
            rest = toks
        else:
            intent, args = parse_command(" ".join(toks))
            if intent in ("start_study", "mark_complete", "add_goal") and not getattr(self, "wake_required", True):
                self.awake_until = 0.0
                if args.get("need_chapter"):
                    self.number_until = now + NUMBER_WINDOW_SECONDS
                log_voice("CMD", text, intent, args, "wake-less (wake_required=false) " + note)
                self.events.put(("cmd", text, intent, args))
                return
            log_voice("IGNORED", text, intent, args, "no wake word " + note)
            self.events.put(("ignored", text, None, None))      # shown dimmed so mic problems are visible
            return
        if not rest:
            log_voice("WAKE", text, note="wake word only, waiting for the command " + note)
            self.events.put(("heard", text, None, None))
            return                              # just "Jarvis": the command comes in the next phrase
        intent, args = parse_command(" ".join(rest))
        if intent:
            self.awake_until = 0.0
            if args.get("need_chapter"):
                self.number_until = now + NUMBER_WINDOW_SECONDS      # the chapter number is probably the next phrase
            log_voice("CMD", text, intent, args, note)
            self.events.put(("cmd", text, intent, args))
        else:
            self.awake_until = now + WAKE_WINDOW_SECONDS      # stay awake so the user can just repeat the command
            log_voice("UNKNOWN", text, None, None, note)
            self.events.put(("unknown", text, None, None))

# ======================================================================
#  HUD DRAWING (OpenCV, on the camera frame)
# ======================================================================
# BGR colours
C_CYAN = (255, 225, 0)       # electric cyan
C_BLUE = (255, 140, 20)      # electric blue
C_RED = (60, 60, 255)
C_AMBER = (40, 190, 255)
C_NAVY = (40, 18, 8)
C_WHITE = (255, 250, 235)


def _arc(layer, c, r, start, span, col, th):
    cv2.ellipse(layer, c, (max(r, 1), max(r, 1)), 0, start, start + span, col, th, cv2.LINE_AA)


def _corner_brackets(layer, w, h, col, L=46, th=3, m=10):
    for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
        cv2.line(layer, (x, y), (x + dx * L, y), col, th, cv2.LINE_AA)
        cv2.line(layer, (x, y), (x, y + dy * L), col, th, cv2.LINE_AA)


C_GOLD = (40, 200, 255)


def draw_hud(frame, lm, status, t, label="", pulse_t=None, praise=None):
    """Return the HUD-rendered frame (new array). `t` = seconds, drives rotation / scan line / flashing."""
    h, w = frame.shape[:2]
    warning = status.warning
    state = status.state
    col = C_RED if warning else (C_AMBER if state in ("paused", "calibrating") else C_CYAN)
    col2 = (80, 80, 255) if warning else C_BLUE
    # cool navy grade
    navy = np.full_like(frame, C_NAVY)
    frame = cv2.addWeighted(frame, 0.78, navy, 0.22, 0)
    layer = np.zeros_like(frame)

    _corner_brackets(layer, w, h, col)
    # faint grid
    for gx in range(0, w, 80):
        cv2.line(frame, (gx, 0), (gx, h), (60, 40, 20), 1)
    for gy in range(0, h, 80):
        cv2.line(frame, (0, gy), (w, gy), (60, 40, 20), 1)
    # top-left / bottom readouts
    cv2.putText(layer, "J.A.R.V.I.S.  OPTICAL SCAN", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(layer, time.strftime("%H:%M:%S"), (w - 112, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(layer, "CAM-01  REC", (24, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.circle(layer, (16, h - 27), 4, C_RED if int(t * 2) % 2 == 0 else col, -1, cv2.LINE_AA)

    if lm is not None:
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r = int(0.66 * max(x2 - x1, y2 - y1))
        ang = (t * 55) % 360
        # arc-reactor style rotating rings
        for k in range(3):
            _arc(layer, (cx, cy), r, ang + k * 120, 78, col, 3)
        for k in range(4):
            _arc(layer, (cx, cy), int(r * 0.86), -ang * 1.7 + k * 90, 38, col2, 2)
        cv2.circle(layer, (cx, cy), int(r * 1.0), col, 1, cv2.LINE_AA)
        # tick ring
        for i in range(0, 360, 10):
            a = math.radians(i + ang * 0.3)
            r1, r2 = r + 6, r + (14 if i % 30 == 0 else 9)
            cv2.line(layer, (int(cx + r1 * math.cos(a)), int(cy + r1 * math.sin(a))),
                     (int(cx + r2 * math.cos(a)), int(cy + r2 * math.sin(a))), col, 1, cv2.LINE_AA)
        # inner dotted ring + spokes (arc-reactor core feel)
        for i in range(12):
            a = math.radians(i * 30 - ang * 0.8)
            cv2.circle(layer, (int(cx + r * 0.72 * math.cos(a)), int(cy + r * 0.72 * math.sin(a))), 2, col2, -1,
                       cv2.LINE_AA)
        # crosshair gaps
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(layer, (cx + dx * (r + 18), cy + dy * (r + 18)), (cx + dx * (r + 40), cy + dy * (r + 40)), col, 2,
                     cv2.LINE_AA)
        # eyes + iris
        for ids in (LEFT_EYE, RIGHT_EYE):
            pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in ids], np.int32)
            cv2.polylines(layer, [pts], True, C_WHITE, 1, cv2.LINE_AA)
        for i in (468, 473):
            if i < len(lm):
                cv2.circle(layer, (int(lm[i].x * w), int(lm[i].y * h)), 3, C_CYAN, -1, cv2.LINE_AA)
        # eye-gaze lines (from each iris, pointing where the eyes look)
        m = status.metrics
        gyaw, gpit = (m[3], m[4]) if m and len(m) >= 5 else (0.0, 0.0)
        gcol = C_RED if (m and len(m) >= 7 and abs(m[5]) > 0 and status.warning) else C_WHITE
        for i in (468, 473):
            if i < len(lm):
                ip = (int(lm[i].x * w), int(lm[i].y * h))
                cv2.arrowedLine(layer, ip, (int(ip[0] + gyaw * 2.2), int(ip[1] - gpit * 2.2)), gcol, 2, cv2.LINE_AA,
                                tipLength=0.35)
        # head-direction arrow
        pitch, yaw = (status.metrics[0], status.metrics[1]) if status.metrics else (0, 0)
        nose = (int(lm[1].x * w), int(lm[1].y * h))
        tip = (int(nose[0] + yaw * 3), int(nose[1] - pitch * 3))
        cv2.arrowedLine(layer, nose, tip, col, 3, cv2.LINE_AA, tipLength=0.3)
        tag = f"HEAD {yaw:+.0f}/{pitch:+.0f}  GAZE {gyaw:+.0f}/{gpit:+.0f}"
        cv2.putText(layer, tag, (max(cx - r, 8), max(cy - r - 24, 52)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1,
                    cv2.LINE_AA)
        if label:
            cv2.putText(layer, label, (max(cx - r, 8), min(cy + r + 38, h - 50)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1,
                        cv2.LINE_AA)
    else:
        cv2.putText(layer, "NO TARGET", (w // 2 - 60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)

    # glow
    glow = cv2.GaussianBlur(layer, (0, 0), 6)
    frame = cv2.add(frame, glow)
    frame = cv2.add(frame, layer)
    # scan line
    sy = int((t * 110) % h)
    for k in range(14):
        yy = sy - k
        if 0 <= yy < h:
            a = 0.16 * (1 - k / 14)
            frame[yy] = np.clip(frame[yy].astype(np.float32) * (1 - a) + np.array(col, np.float32) * a, 0, 255).astype(np.uint8)

    if state == "calibrating":
        msg = f"CALIBRATING  {int(status.calib * 100)}%  -  sit as you normally study"
        cv2.putText(frame, msg, (w // 2 - 230, h - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_AMBER, 1, cv2.LINE_AA)

    if warning:
        p = 0.5 + 0.5 * math.sin((pulse_t if pulse_t is not None else t) * 9)
        red = np.zeros_like(frame)
        red[:] = (30, 30, 235)
        frame = cv2.addWeighted(frame, 1 - 0.30 * p, red, 0.30 * p, 0)
        bt = int(6 + 10 * p)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (40, 40, 255), bt)
        bh = 86
        by = h // 2 - bh // 2
        band = frame.copy()
        cv2.rectangle(band, (0, by), (w, by + bh), (10, 10, 60), -1)
        frame = cv2.addWeighted(band, 0.78, frame, 0.22, 0)
        cv2.line(frame, (0, by), (w, by), (60, 60, 255), 2)
        cv2.line(frame, (0, by + bh), (w, by + bh), (60, 60, 255), 2)
        txt = "WARNING: FOCUS LOST - RETURN TO STUDY"
        scale = min(0.9, (w - 40) / (len(txt) * 17.5))
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        cv2.putText(frame, txt, ((w - tw) // 2, by + 38), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        rs = f"REASON: {status.reason.upper()}"
        (tw, _), _ = cv2.getTextSize(rs, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(frame, rs, ((w - tw) // 2, by + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 160, 255), 2, cv2.LINE_AA)
    if praise and not warning:
        p = 0.5 + 0.5 * math.sin(t * 6)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), C_GOLD if p > 0.5 else C_CYAN, 6)
        by, bh = 52, 62
        band = frame.copy()
        cv2.rectangle(band, (0, by), (w, by + bh), (8, 36, 52), -1)
        frame = cv2.addWeighted(band, 0.80, frame, 0.20, 0)
        cv2.line(frame, (0, by), (w, by), C_GOLD, 2)
        cv2.line(frame, (0, by + bh), (w, by + bh), C_CYAN, 2)
        txt = f"* {praise} *"
        scale = min(0.85, (w - 40) / (len(txt) * 17.5))
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        cv2.putText(frame, txt, ((w - tw) // 2, by + 30), cv2.FONT_HERSHEY_DUPLEX, scale, C_GOLD, 2, cv2.LINE_AA)
        sub = "WELL DONE"
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(frame, sub, ((w - tw) // 2, by + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_CYAN, 1, cv2.LINE_AA)
    return frame

# ======================================================================
#  TKINTER UI (JARVIS HUD)
# ======================================================================
BG, PANEL, EDGE = "#050b16", "#0a1628", "#0e4a7a"
CYAN, BLUE, RED, AMBER, GREEN = "#00e5ff", "#1e90ff", "#ff3b4a", "#ffb020", "#2cff9a"
TXT, DIM = "#cfeaff", "#6b8aa8"
GOLD = "#ffc933"
GRADE_HEX = {"S": GOLD, "A": GREEN, "B": "#5ab4ff", "C": AMBER, "F": RED, "-": DIM}
PRAISE_TAGS = {"streak_25": "25 MIN STREAK", "streak_50": "50 MIN STREAK", "goal_done": "GOAL COMPLETE",
               "all_goals": "ALL GOALS COMPLETE", "high_focus": "HIGH FOCUS", "personal_best": "NEW PERSONAL BEST"}
STATE_HEX = {"focused": CYAN, "distracted": AMBER, "drowsy": RED, "away": "#8a8f98", "paused": BLUE,
             "calibrating": "#c58bff"}
TL_HEX = {"focused": "#0fb5d6", "distracted": "#ff9f1c", "drowsy": "#ff3b4a", "away": "#555b66", "paused": "#1e5aa8",
          "calibrating": "#8a5cc7"}
OTHER_SUBJECT = "Other"
PICK_KINDS = ["Chapters / case studies", "Revision (RTP / MTP / PYQP)", "Everything"]


TARGET_FPS = 15                       # camera frames processed + drawn per second (plenty for head pose, easy on the CPU)
FRAME_INTERVAL = 1.0 / TARGET_FPS
CAMERA_LOST_AFTER = 2.5               # seconds without a frame before "camera disconnected" is shown


class CameraSource:
    """Reads the webcam on its own thread (the Tk thread never blocks on the driver) and reopens it if it
    disappears (unplugged, taken by another app, laptop sleep). read() returns the newest NEW frame or None."""

    def __init__(self, index=CAMERA_INDEX, opener=None):
        self.index = index
        self._opener = opener or self._open_default
        self.cap = None
        self._lock = threading.Lock()
        self._frame, self._fid, self._seen = None, 0, 0
        self.last_frame_t = 0.0
        self._t_start = time.time()
        self.reconnects = 0
        self._stop = threading.Event()
        self.cap = self._try_open()
        self.ok = True                    # always "ok": a missing camera is retried in the background
        self.opened_at_start = self.cap is not None
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def _open_default(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _try_open(self):
        try:
            return self._opener()
        except Exception:
            log_error("camera open")
            return None

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            try:
                if self.cap is None:
                    if self._stop.wait(2.0):
                        break
                    self.cap = self._try_open()
                    if self.cap is not None:
                        self.reconnects += 1
                        fails = 0
                    continue
                good, frame = self.cap.read()
                if good and frame is not None:
                    fails = 0
                    with self._lock:
                        self._frame, self._fid = frame, self._fid + 1
                        self.last_frame_t = time.time()
                else:
                    fails += 1
                    time.sleep(0.03)
                    if fails >= 40:              # ~1.5 s of nothing: drop it and reopen
                        self._drop()
                        fails = 0
            except Exception:
                log_error("camera read")
                self._drop()
                self._stop.wait(1.0)

    def _drop(self):
        cap, self.cap = self.cap, None
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def read(self):
        with self._lock:
            if self._fid == self._seen:
                return None
            self._seen = self._fid
            return self._frame

    def lost(self):
        """True when no frame has arrived for a while (camera missing / unplugged / busy)."""
        return time.time() - (self.last_frame_t or self._t_start) > CAMERA_LOST_AFTER

    def release(self):
        self._stop.set()
        try:
            self._thread.join(2.0)
        except Exception:
            pass
        self._drop()


class ImageSource:
    """Test helper: a still image standing in for the camera."""

    def __init__(self, path):
        self.img = cv2.imread(path)
        self.ok = self.img is not None

    def read(self):
        return self.img.copy()

    def lost(self):
        return False

    def release(self):
        pass


def kind_filter_ok(kind_choice, item):
    if kind_choice == PICK_KINDS[0]:
        return item["kind"] in CORE_KINDS
    if kind_choice == PICK_KINDS[1]:
        return item["kind"] not in CORE_KINDS
    return True


class App:
    def __init__(self, root, source, landmarker, store, beeper, voice, engine, tk, ttk, ImageTk, Image, vctl=None):
        self.tk, self.ttk, self.ImageTk, self.Image = tk, ttk, ImageTk, Image
        self.root, self.source, self.landmarker = root, source, landmarker
        self.store, self.beeper, self.voice, self.engine = store, beeper, voice, engine
        self.t0 = time.time()
        self.pose_override = None      # tests only
        self.running = True
        self.settings = voice.settings if getattr(voice, 'settings', None) else load_settings()
        self.vctl = vctl
        self.praise_text, self.praise_tag, self.praise_until = "", "", 0.0
        self._streak_flags = set()
        self._warn_prev = int(store.study.get("warnings", 0))
        self._wc_seen = 0
        try:
            self._best_prev = best_focus_before(store.day)
        except Exception:
            self._best_prev = 0.0
        self.voice.ctx_fn = self.roast_ctx
        self.vc_heard, self.vc_heard_t, self.vc_reply, self.vc_reply_t = "", 0.0, "", 0.0
        self.vc_kind = ""
        self.pending = None            # start-study waiting for a chapter number
        try:
            self._prev_waste = sum(r['seconds'] for r in read_log(store.day) if r['state'] in ('distracted', 'away', 'drowsy'))
        except Exception:
            self._prev_waste = 0.0
        self.engine.set_sensitivity(self.settings.get("sensitivity", DEFAULT_SENSITIVITY))
        self.today_prev = today_focus_so_far(store.day)
        self.excel_notice = ""
        self._excel_due = time.time() + EXCEL_REFRESH_SECONDS
        self._excel_pending_after = None
        self._excel_busy = False
        self.last_beep = 0.0
        self.last_voice_warn = 0.0
        self.last_praise = 0.0
        self.warned_since = None
        self._goal_sig = None
        self._slow_ts = 0
        self._slow_n = 0
        self._photo = None
        self.plan_day_var = tk.StringVar(value="today")
        self.tmono = self._pick_font(["Consolas", "DejaVu Sans Mono", "Courier New"])
        self.tui = self._pick_font(["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"])
        self._build_style()
        self._build()
        self.restore_window()
        self._cam_msg = None
        self._fps_t, self._fps_n, self.fps = time.time(), 0, 0.0
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        root.bind_all("<Key>", self._on_key)
        self.refresh_all()

    # ---------- window size/position memory
    def restore_window(self):
        w = self.settings.get("window")
        if not isinstance(w, dict):
            return
        try:
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            ww, hh, x, y = clamp_window(int(w["w"]), int(w["h"]), int(w["x"]), int(w["y"]), sw, sh)
            self.root.geometry(f"{ww}x{hh}+{x}+{y}")
            if w.get("zoomed"):
                try:
                    self.root.state("zoomed")
                except Exception:
                    pass
        except Exception:
            log_error("restore window")

    def save_window(self):
        try:
            zoomed = False
            try:
                zoomed = self.root.state() == "zoomed"
            except Exception:
                pass
            if zoomed:
                self.root.state("normal")
                self.root.update_idletasks()
            self.settings["window"] = {"w": self.root.winfo_width(), "h": self.root.winfo_height(),
                                       "x": self.root.winfo_x(), "y": self.root.winfo_y(), "zoomed": zoomed}
            save_settings(self.settings)
        except Exception:
            log_error("save window")

    # ---------- helpers
    def _pick_font(self, names):
        from tkinter import font as tkfont
        have = set(tkfont.families(self.root))
        for n in names:
            if n in have:
                return n
        return names[-1]

    def F(self, size, bold=False, mono=False):
        return (self.tmono if mono else self.tui, size, "bold" if bold else "normal")

    def _build_style(self):
        s = self.ttk.Style(self.root)
        try:
            s.theme_use("clam")
        except Exception:
            pass
        s.configure(".", background=BG, foreground=TXT, fieldbackground=PANEL, bordercolor=EDGE, lightcolor=EDGE,
                    darkcolor=EDGE, troughcolor=PANEL, font=self.F(10))
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=DIM, padding=(14, 6), font=self.F(10, True, True))
        s.map("TNotebook.Tab", background=[("selected", "#0d2a47")], foreground=[("selected", CYAN)])
        s.configure("TFrame", background=BG)
        s.configure("P.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=TXT)
        s.configure("TButton", background="#0d2a47", foreground=CYAN, bordercolor=EDGE, padding=(8, 4),
                    font=self.F(9, True, True), focusthickness=0)
        s.map("TButton", background=[("active", "#144a78")], foreground=[("active", "#ffffff")])
        s.configure("Red.TButton", background="#4a0f18", foreground="#ff8a95")
        s.configure("TCheckbutton", background=BG, foreground=TXT, font=self.F(10))
        s.map("TCheckbutton", background=[("active", BG)])
        s.configure("Done.TCheckbutton", background=BG, foreground=GREEN, font=self.F(10))
        s.configure("Pend.TCheckbutton", background=BG, foreground=TXT, font=self.F(10))
        s.configure("TRadiobutton", background=BG, foreground=TXT)
        s.configure("TCombobox", fieldbackground=PANEL, background="#0d2a47", foreground=TXT, arrowcolor=CYAN,
                    selectbackground=PANEL, selectforeground=TXT)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TXT)])
        s.configure("TEntry", fieldbackground=PANEL, foreground=TXT, insertcolor=CYAN)
        s.configure("TSpinbox", fieldbackground=PANEL, foreground=TXT, arrowcolor=CYAN)
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TXT, rowheight=22, borderwidth=0,
                    font=self.F(9))
        s.configure("Treeview.Heading", background="#0d2a47", foreground=CYAN, font=self.F(9, True, True))
        s.map("Treeview", background=[("selected", "#144a78")], foreground=[("selected", "#ffffff")])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", TXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#144a78")
        self.root.configure(bg=BG)

    def lbl(self, parent, text="", size=10, bold=False, mono=False, fg=TXT, bg=BG, **kw):
        return self.tk.Label(parent, text=text, font=self.F(size, bold, mono), fg=fg, bg=bg, **kw)

    # ---------- layout
    def _build(self):
        tk, ttk = self.tk, self.ttk
        self.root.title("J.A.R.V.I.S. FOCUS MONITOR")
        self.root.geometry("1320x850")
        self.root.minsize(1180, 780)
        left = tk.Frame(self.root, bg=BG)
        left.pack(side="left", fill="y", padx=(10, 6), pady=8)
        right = tk.Frame(self.root, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(6, 10), pady=8)

        # --- left: header, video, banner, controls
        hdr = tk.Frame(left, bg=BG)
        hdr.pack(fill="x")
        self.lbl(hdr, "J.A.R.V.I.S.  FOCUS MONITOR", 17, True, True, CYAN).pack(anchor="w")
        self.sys_lbl = self.lbl(hdr, "SYSTEMS NOMINAL", 10, True, True, GREEN)
        self.sys_lbl.pack(anchor="w")
        vbox = tk.Frame(left, bg="#000000", width=644, height=484, highlightthickness=2, highlightbackground=EDGE)
        vbox.pack(pady=(6, 4))
        vbox.pack_propagate(False)
        self.video = tk.Label(vbox, bg="#000000", bd=0)
        self.video.pack(expand=True)
        self.banner = tk.Label(left, text="", font=self.F(11, True, True), bg=BG, fg=GREEN, height=2, wraplength=630)
        self.banner.pack(fill="x")
        self.vc_cv = tk.Canvas(left, width=640, height=52, bg=BG, highlightthickness=0)
        self.vc_cv.pack(pady=(2, 0))
        ctl = tk.Frame(left, bg=BG)
        ctl.pack(fill="x", pady=(4, 0))
        self.btn_beep = ttk.Button(ctl, command=self.toggle_beep)
        self.btn_voice = ttk.Button(ctl, command=self.toggle_voice)
        self.btn_mic = ttk.Button(ctl, command=self.toggle_mic)
        self.btn_pause = ttk.Button(ctl, command=self.toggle_pause)
        self.btn_cal = ttk.Button(ctl, text="RECALIBRATE (C)", command=self.recalibrate)
        self.btn_quit = ttk.Button(ctl, text="QUIT (Q)", style="Red.TButton", command=self.quit)
        for b in (self.btn_beep, self.btn_voice, self.btn_mic, self.btn_pause, self.btn_cal, self.btn_quit):
            b.pack(side="left", padx=(0, 5))
        sens = tk.Frame(left, bg=BG)
        sens.pack(fill="x", pady=(5, 0))
        self.lbl(sens, "SENSITIVITY", 9, True, True, CYAN).pack(side="left")
        self.sens_box = ttk.Combobox(sens, state="readonly", width=9, values=list(SENSITIVITY.keys()))
        self.sens_box.set(self.settings.get("sensitivity", DEFAULT_SENSITIVITY))
        self.sens_box.pack(side="left", padx=8)
        self.sens_box.bind("<<ComboboxSelected>>", lambda e: self.on_sensitivity())
        self.sens_info = self.lbl(sens, "", 8, False, True, DIM)
        self.sens_info.pack(side="left")
        self.notice = self.lbl(left, "", 9, False, True, DIM, anchor="w", justify="left", wraplength=640)
        self.notice.pack(fill="x", pady=(6, 0))
        self.sound_lbl = self.lbl(left, "", 9, False, True, DIM, anchor="w")
        self.sound_lbl.pack(fill="x")

        # --- right: notebook
        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self.tab_mon = tk.Frame(nb, bg=BG)
        self.tab_plan = tk.Frame(nb, bg=BG)
        self.tab_syl = tk.Frame(nb, bg=BG)
        self.tab_study = tk.Frame(nb, bg=BG)
        nb.add(self.tab_mon, text="  MONITOR  ")
        nb.add(self.tab_plan, text="  PLAN  ")
        nb.add(self.tab_syl, text="  SYLLABUS  ")
        nb.add(self.tab_study, text="  STUDY LOG  ")
        self._build_monitor()
        self._build_plan()
        self._build_syllabus()
        self._build_study()

    # ---------- MONITOR tab
    def _build_monitor(self):
        tk = self.tk
        f = self.tab_mon
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", padx=10, pady=(8, 0))
        self.state_lbl = self.lbl(top, "FOCUSED", 22, True, True, CYAN)
        self.state_lbl.pack(side="left")
        self.reason_lbl = self.lbl(top, "", 10, False, True, DIM)
        self.reason_lbl.pack(side="left", padx=12)
        self.lbl(f, "FOCUSED TODAY", 9, False, True, DIM).pack(anchor="w", padx=10)
        self.today_lbl = self.lbl(f, "0h 00m 00s", 34, True, True, "#ffffff")
        self.today_lbl.pack(anchor="w", padx=10)
        self.target_cv = tk.Canvas(f, width=600, height=20, bg=BG, highlightthickness=0)
        self.target_cv.pack(anchor="w", padx=10)
        self.sess_lbl = self.lbl(f, "", 10, False, True, TXT)
        self.sess_lbl.pack(anchor="w", padx=10, pady=(2, 0))
        wf = tk.Frame(f, bg=BG)
        wf.pack(fill="x", padx=10, pady=(3, 0))
        self.grade_lbl = self.lbl(wf, "GRADE --", 12, True, True, DIM)
        self.grade_lbl.pack(side="right")
        self.lbl(wf, "TIME WASTED TODAY", 9, True, True, DIM).pack(side="left")
        self.waste_lbl = self.lbl(wf, "0h 00m 00s", 16, True, True, AMBER)
        self.waste_lbl.pack(side="left", padx=8)
        self.waste_info = self.lbl(wf, "", 8, False, True, DIM)
        self.waste_info.pack(side="left")
        self.lbl(f, "LAST 5 MINUTES", 8, False, True, DIM).pack(anchor="w", padx=10, pady=(4, 0))
        self.tl_cv = tk.Canvas(f, width=600, height=22, bg=PANEL, highlightthickness=0)
        self.tl_cv.pack(anchor="w", padx=10)
        self.gauge_cv = tk.Canvas(f, width=600, height=108, bg=BG, highlightthickness=0)
        self.gauge_cv.pack(anchor="w", padx=10, pady=(4, 0))
        self.study_now = self.lbl(f, "", 10, True, True, CYAN, anchor="w")
        self.study_now.pack(fill="x", padx=10, pady=(2, 2))
        gh = tk.Frame(f, bg=BG)
        gh.pack(fill="x", padx=10)
        self.goal_hdr = self.lbl(gh, "TODAY'S GOALS", 10, True, True, CYAN)
        self.goal_hdr.pack(side="left")
        self.goal_count = self.lbl(gh, "", 10, True, True, "#ffffff")
        self.goal_count.pack(side="left", padx=10)
        self.carry_frame = tk.Frame(f, bg="#2a1c05")
        self.carry_lbl = self.lbl(self.carry_frame, "", 9, False, True, AMBER, bg="#2a1c05")
        self.carry_lbl.pack(side="left", padx=6, pady=3)
        self.ttk.Button(self.carry_frame, text="MOVE TO TODAY", command=self.move_carried).pack(side="right", padx=4, pady=2)
        self.goal_holder = tk.Frame(f, bg=PANEL, height=118)
        self.goal_holder.pack(fill="x", padx=10, pady=(2, 4))
        self.goal_holder.pack_propagate(False)
        self.goal_canvas = tk.Canvas(self.goal_holder, bg=PANEL, highlightthickness=0)
        sb = self.ttk.Scrollbar(self.goal_holder, orient="vertical", command=self.goal_canvas.yview)
        self.goal_inner = tk.Frame(self.goal_canvas, bg=BG)
        self.goal_inner.bind("<Configure>", lambda e: self.goal_canvas.configure(scrollregion=self.goal_canvas.bbox("all")))
        self.goal_canvas.create_window((0, 0), window=self.goal_inner, anchor="nw")
        self.goal_canvas.configure(yscrollcommand=sb.set)
        self.goal_canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.lbl(f, "SYLLABUS PROGRESS", 9, True, True, CYAN).pack(anchor="w", padx=10)
        self.prog_cv = tk.Canvas(f, width=600, height=122, bg=BG, highlightthickness=0)
        self.prog_cv.pack(anchor="w", padx=10)

    def draw_bar(self, cv, x, y, w, h, frac, color, back="#10243b"):
        cv.create_rectangle(x, y, x + w, y + h, fill=back, outline=EDGE)
        if frac > 0:
            cv.create_rectangle(x, y, x + max(2, int(w * min(frac, 1))), y + h, fill=color, outline="")

    def draw_progress(self, cv, compact=True, force=False):
        papers = [p for p in self.store.syl.papers if not p.get("optional")]
        sig = tuple((p["id"], self.store.prog.is_done(i["id"])) for p in papers for i in p["items"])
        cache = self.__dict__.setdefault("_prog_sig", {})
        if not force and cache.get(str(cv)) == sig:
            return                       # nothing changed: do not rebuild ~60 canvas items
        cache[str(cv)] = sig
        cv.delete("all")
        colw = 300
        rows = (len(papers) + 1) // 2
        for i, p in enumerate(papers):
            st = paper_stats(self.store.syl, self.store.prog, p)
            cx = (i // rows) * colw
            cy = 4 + (i % rows) * 20
            cv.create_text(cx, cy + 8, text=p["short"][:14], anchor="w", fill=TXT, font=self.F(8, False, True))
            self.draw_bar(cv, cx + 98, cy + 2, 120, 12, st.pct / 100, GREEN if st.pct >= 99.9 else CYAN)
            cv.create_text(cx + 224, cy + 8, text=f"{st.done}/{st.total} {st.pct:.0f}%", anchor="w", fill=DIM,
                           font=self.F(8, False, True))
        o = overall_stats(self.store.syl, self.store.prog)
        oy = 4 + rows * 20 + 4
        cv.create_text(0, oy + 8, text="OVERALL", anchor="w", fill=CYAN, font=self.F(9, True, True))
        self.draw_bar(cv, 98, oy + 1, 330, 14, o.pct / 100, BLUE)
        cv.create_text(436, oy + 8, text=f"{o.done}/{o.total} chapters  {o.pct:.0f}%", anchor="w", fill="#ffffff",
                       font=self.F(9, True, True))

    # ---------- PLAN tab (Plan Today / Plan Tomorrow)
    def _build_plan(self):
        tk, ttk = self.tk, self.ttk
        f = self.tab_plan
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", padx=10, pady=(8, 2))
        self.lbl(top, "PLAN", 12, True, True, CYAN).pack(side="left")
        self.rb_today = ttk.Radiobutton(top, text="Today", value="today", variable=self.plan_day_var,
                                        command=self.refresh_plan)
        self.rb_tom = ttk.Radiobutton(top, text="Tomorrow", value="tomorrow", variable=self.plan_day_var,
                                      command=self.refresh_plan)
        self.rb_today.pack(side="left", padx=(14, 6))
        self.rb_tom.pack(side="left", padx=6)
        self.plan_date_lbl = self.lbl(top, "", 9, False, True, DIM)
        self.plan_date_lbl.pack(side="left", padx=10)
        tg = tk.Frame(f, bg=BG)
        tg.pack(fill="x", padx=10, pady=2)
        self.lbl(tg, "Focus-hours target:", 9, False, True, TXT).pack(side="left")
        self.target_var = tk.StringVar()
        ttk.Spinbox(tg, from_=0, to=16, increment=0.5, width=5, textvariable=self.target_var).pack(side="left", padx=6)
        ttk.Button(tg, text="SET TARGET", command=self.set_target).pack(side="left")
        self.lbl(tg, "(blank / 0 = no target)", 8, False, True, DIM).pack(side="left", padx=8)

        # picker
        self.lbl(f, "PICK FROM SYLLABUS  (double-click or select + ADD)", 9, True, True, CYAN).pack(anchor="w", padx=10, pady=(6, 0))
        pf = tk.Frame(f, bg=BG)
        pf.pack(fill="x", padx=10, pady=2)
        self.pick_paper = ttk.Combobox(pf, state="readonly", width=24,
                                       values=["All papers"] + [p["short"] for p in self.store.syl.papers])
        self.pick_paper.set("All papers")
        self.pick_paper.pack(side="left", padx=(0, 6))
        self.pick_kind = ttk.Combobox(pf, state="readonly", width=26, values=PICK_KINDS)
        self.pick_kind.set(PICK_KINDS[0])
        self.pick_kind.pack(side="left", padx=(0, 6))
        self.pick_pending = tk.BooleanVar(value=True)
        ttk.Checkbutton(pf, text="Pending only", variable=self.pick_pending, command=self.refresh_picker).pack(side="left")
        for w in (self.pick_paper, self.pick_kind):
            w.bind("<<ComboboxSelected>>", lambda e: self.refresh_picker())
        tf = tk.Frame(f, bg=BG)
        tf.pack(fill="both", expand=True, padx=10)
        self.pick_tree = ttk.Treeview(tf, columns=("kind",), show="tree", selectmode="extended", height=9)
        self.pick_tree.column("#0", width=480)
        self.pick_tree.column("kind", width=80, anchor="w")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.pick_tree.yview)
        self.pick_tree.configure(yscrollcommand=sb.set)
        self.pick_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.pick_tree.bind("<Double-1>", lambda e: self.add_selected_to_plan())
        self.pick_tree.tag_configure("paper", foreground=CYAN)
        self.pick_tree.tag_configure("pending", foreground="#ffd479")
        self.pick_tree.tag_configure("done", foreground=GREEN)
        ab = tk.Frame(f, bg=BG)
        ab.pack(fill="x", padx=10, pady=3)
        ttk.Button(ab, text="ADD SELECTED  >>", command=self.add_selected_to_plan).pack(side="left")
        self.task_entry = ttk.Entry(ab, width=34)
        self.task_entry.pack(side="left", padx=(14, 4))
        self.task_entry.bind("<Return>", lambda e: self.add_free_task())
        ttk.Button(ab, text="ADD FREE-TEXT TASK", command=self.add_free_task).pack(side="left")

        # plan list
        self.plan_hdr = self.lbl(f, "PLANNED", 9, True, True, CYAN)
        self.plan_hdr.pack(anchor="w", padx=10, pady=(4, 0))
        self.plan_carry = tk.Frame(f, bg="#2a1c05")
        self.plan_carry_lbl = self.lbl(self.plan_carry, "", 9, False, True, AMBER, bg="#2a1c05")
        self.plan_carry_lbl.pack(side="left", padx=6, pady=3)
        ttk.Button(self.plan_carry, text="MOVE TO TODAY", command=self.move_carried).pack(side="right", padx=4, pady=2)
        lf = tk.Frame(f, bg=BG)
        lf.pack(fill="both", expand=True, padx=10)
        self.plan_tree = ttk.Treeview(lf, columns=("done", "paper"), show="tree headings", selectmode="extended", height=6)
        self.plan_tree.heading("#0", text="Item")
        self.plan_tree.heading("done", text="Done")
        self.plan_tree.heading("paper", text="Paper")
        self.plan_tree.column("#0", width=380)
        self.plan_tree.column("done", width=60, anchor="center")
        self.plan_tree.column("paper", width=110)
        sb2 = ttk.Scrollbar(lf, orient="vertical", command=self.plan_tree.yview)
        self.plan_tree.configure(yscrollcommand=sb2.set)
        self.plan_tree.pack(side="left", fill="both", expand=True)
        sb2.pack(side="right", fill="y")
        self.plan_tree.tag_configure("done", foreground=GREEN)
        self.plan_tree.tag_configure("pending", foreground="#ffd479")
        self.plan_tree.bind("<Double-1>", lambda e: self.toggle_plan_selected())
        pb = tk.Frame(f, bg=BG)
        pb.pack(fill="x", padx=10, pady=(3, 8))
        ttk.Button(pb, text="TOGGLE DONE", command=self.toggle_plan_selected).pack(side="left")
        ttk.Button(pb, text="REMOVE", style="Red.TButton", command=self.remove_plan_selected).pack(side="left", padx=6)

    def plan_day(self):
        return self.store.day if self.plan_day_var.get() == "today" else self.store.tomorrow()

    def refresh_picker(self):
        tr = self.pick_tree
        tr.delete(*tr.get_children())
        want = self.pick_paper.get()
        kind = self.pick_kind.get()
        pend = self.pick_pending.get()
        for p in self.store.syl.papers:
            if want not in ("All papers", p["short"]):
                continue
            items = [i for i in p["items"] if kind_filter_ok(kind, i) and not (pend and self.store.prog.is_done(i["id"]))]
            if not items:
                continue
            tr.insert("", "end", iid="P:" + p["id"], text=p["name"], open=(want != "All papers" or len(items) < 12),
                      tags=("paper",))
            for i in items:
                done = self.store.prog.is_done(i["id"])
                tr.insert("P:" + p["id"], "end", iid=i["id"], text=("✔ " if done else "○ ") + i["title"],
                          values=(KIND_LABEL.get(i["kind"], ""),), tags=("done" if done else "pending",))

    def add_selected_to_plan(self):
        day = self.plan_day()
        n = 0
        for iid in self.pick_tree.selection():
            if iid.startswith("P:"):
                for ch in self.pick_tree.get_children(iid):
                    n += bool(self.store.add_syllabus_goal(day, ch))
            elif self.store.add_syllabus_goal(day, iid):
                n += 1
        self.refresh_plan()
        self.refresh_goals(force=True)

    def add_free_task(self):
        txt = self.task_entry.get().strip()
        if txt and self.store.add_goal(self.plan_day(), txt):
            self.task_entry.delete(0, "end")
        self.refresh_plan()
        self.refresh_goals(force=True)

    def set_target(self):
        try:
            v = float(self.target_var.get() or 0)
        except ValueError:
            v = 0
        self.store.set_target(self.plan_day(), v if v > 0 else None)
        self.refresh_plan()
        self.refresh_goals(force=True)
        self.schedule_excel()

    def refresh_plan(self):
        day = self.plan_day()
        self.plan_date_lbl.config(text=day)
        g = self.store.goals(day)
        self.target_var.set("" if not g.get("target_hours") else f"{g['target_hours']:g}")
        tr = self.plan_tree
        tr.delete(*tr.get_children())
        for it in g["items"]:
            tag = "done" if it["done"] else "pending"
            carried = "   [carried over]" if it.get("carried_from") else ""
            tr.insert("", "end", iid=it["uid"], text=("✔ " if it["done"] else "○ ") + it["title"] + carried,
                      values=("yes" if it["done"] else "no", it.get("paper", "")), tags=(tag,))
        d, n = self.store.goal_counts(day)
        tgt = g.get("target_hours")
        self.plan_hdr.config(text=f"PLANNED FOR {day}:  {d} of {n} done" + (f"   |   focus target {tgt:g} h" if tgt else ""))
        co = self.store.carried_over() if day == self.store.day else []
        if co:
            self.plan_carry_lbl.config(text=f"{len(co)} unfinished goal(s) carried over from yesterday")
            self.plan_carry.pack(fill="x", padx=10, before=self.plan_tree.master)
        else:
            self.plan_carry.pack_forget()
        self.refresh_picker()

    def toggle_plan_selected(self):
        day = self.plan_day()
        g = self.store.goals(day)
        by = {i["uid"]: i for i in g["items"]}
        for uid in self.plan_tree.selection():
            if uid in by:
                self.store.toggle_goal(day, uid, not by[uid]["done"])
        self.after_progress_change()

    def remove_plan_selected(self):
        for uid in self.plan_tree.selection():
            self.store.remove_goal(self.plan_day(), uid)
        self.refresh_plan()
        self.refresh_goals(force=True)

    def move_carried(self):
        n = self.store.move_carried()
        self.refresh_plan()
        self.refresh_goals(force=True)
        self.set_notice(f"Moved {n} goal(s) from yesterday to today")

    # ---------- SYLLABUS tab
    def _build_syllabus(self):
        tk, ttk = self.tk, self.ttk
        f = self.tab_syl
        self.syl_cv = tk.Canvas(f, width=600, height=122, bg=BG, highlightthickness=0)
        self.syl_cv.pack(anchor="w", padx=10, pady=(8, 2))
        bar = tk.Frame(f, bg=BG)
        bar.pack(fill="x", padx=10, pady=2)
        self.syl_paper = ttk.Combobox(bar, state="readonly", width=24,
                                      values=["All papers"] + [p["short"] for p in self.store.syl.papers])
        self.syl_paper.set("All papers")
        self.syl_paper.pack(side="left", padx=(0, 6))
        self.syl_kind = ttk.Combobox(bar, state="readonly", width=26, values=PICK_KINDS)
        self.syl_kind.set(PICK_KINDS[2])
        self.syl_kind.pack(side="left", padx=(0, 6))
        self.syl_pending = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Pending only", variable=self.syl_pending, command=self.refresh_syllabus).pack(side="left")
        for w in (self.syl_paper, self.syl_kind):
            w.bind("<<ComboboxSelected>>", lambda e: self.refresh_syllabus())
        tf = tk.Frame(f, bg=BG)
        tf.pack(fill="both", expand=True, padx=10, pady=2)
        self.syl_tree = ttk.Treeview(tf, columns=("status", "date"), show="tree headings", selectmode="browse")
        self.syl_tree.heading("#0", text="Paper / chapter / item")
        self.syl_tree.heading("status", text="Status")
        self.syl_tree.heading("date", text="Completed on")
        self.syl_tree.column("#0", width=410)
        self.syl_tree.column("status", width=80, anchor="center")
        self.syl_tree.column("date", width=100, anchor="center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.syl_tree.yview)
        self.syl_tree.configure(yscrollcommand=sb.set)
        self.syl_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.syl_tree.tag_configure("paper", foreground=CYAN, font=self.F(9, True))
        self.syl_tree.tag_configure("done", foreground=GREEN)
        self.syl_tree.tag_configure("pending", foreground="#ffd479")
        self.syl_tree.bind("<<TreeviewSelect>>", lambda e: self.on_syl_select())
        self.syl_tree.bind("<Double-1>", lambda e: self.toggle_syl_selected())
        self.syl_tree.bind("<space>", lambda e: self.toggle_syl_selected())
        self.syl_detail = self.lbl(f, "", 9, False, True, DIM, anchor="w", justify="left", wraplength=600)
        self.syl_detail.pack(fill="x", padx=10)
        bb = tk.Frame(f, bg=BG)
        bb.pack(fill="x", padx=10, pady=(2, 8))
        ttk.Button(bb, text="TOGGLE COMPLETE", command=self.toggle_syl_selected).pack(side="left")
        ttk.Button(bb, text="ADD TO TODAY'S PLAN", command=lambda: self.plan_from_syl("today")).pack(side="left", padx=6)
        ttk.Button(bb, text="ADD TO TOMORROW", command=lambda: self.plan_from_syl("tomorrow")).pack(side="left")

    def refresh_syllabus(self):
        tr = self.syl_tree
        open_state = {i: tr.item(i, "open") for i in tr.get_children()}
        tr.delete(*tr.get_children())
        want, kind, pend = self.syl_paper.get(), self.syl_kind.get(), self.syl_pending.get()
        for p in self.store.syl.papers:
            if want not in ("All papers", p["short"]):
                continue
            items = [i for i in p["items"] if kind_filter_ok(kind, i) and not (pend and self.store.prog.is_done(i["id"]))]
            if not items:
                continue
            st = paper_stats(self.store.syl, self.store.prog, p)
            label = f"{p['short']}  -  {st.done}/{st.total} chapters ({st.pct:.0f}%)"
            label += f"  |  revision {st.rev_done}/{st.rev_total}" if st.rev_total else ""
            pid = "P:" + p["id"]
            tr.insert("", "end", iid=pid, text=label, tags=("paper",), open=open_state.get(pid, want != "All papers" or p is self.store.syl.papers[0]))
            for i in items:
                pr = self.store.prog.get(i["id"])
                done = bool(pr.get("done"))
                tr.insert(pid, "end", iid=i["id"], text=i["title"], values=("DONE" if done else "PENDING",
                          pr.get("date", "") if done else ""), tags=("done" if done else "pending",))
        self.draw_progress(self.syl_cv)

    def on_syl_select(self):
        sel = self.syl_tree.selection()
        if not sel or sel[0].startswith("P:"):
            self.syl_detail.config(text="")
            return
        it = self.store.syl.item.get(sel[0])
        if it:
            txt = it["title"]
            if it.get("units"):
                txt += "\nUnits: " + ", ".join(it["units"])
            self.syl_detail.config(text=txt)

    def toggle_syl_selected(self):
        sel = self.syl_tree.selection()
        if not sel or sel[0].startswith("P:"):
            return
        self.store.toggle_item(sel[0], not self.store.prog.is_done(sel[0]))
        self.after_progress_change(keep=sel[0])

    def plan_from_syl(self, which):
        sel = self.syl_tree.selection()
        if not sel or sel[0].startswith("P:"):
            return
        day = self.store.day if which == "today" else self.store.tomorrow()
        self.store.add_syllabus_goal(day, sel[0])
        self.refresh_plan()
        self.refresh_goals(force=True)
        self.set_notice(f"Added to {which}'s plan")

    # ---------- STUDY LOG tab
    def _build_study(self):
        tk, ttk = self.tk, self.ttk
        f = self.tab_study
        self.lbl(f, "CURRENTLY STUDYING", 11, True, True, CYAN).pack(anchor="w", padx=10, pady=(10, 2))
        r1 = tk.Frame(f, bg=BG)
        r1.pack(fill="x", padx=10, pady=2)
        self.lbl(r1, "Subject", 9, False, True, DIM, width=8, anchor="w").pack(side="left")
        subs = [p["short"] for p in self.store.syl.papers if p["id"] != "SPOM-OTHER"] + ["Other SPOM", OTHER_SUBJECT]
        self.cur_subject = ttk.Combobox(r1, state="readonly", width=30, values=subs)
        self.cur_subject.pack(side="left")
        self.cur_subject.bind("<<ComboboxSelected>>", lambda e: self.on_subject_change())
        r2 = tk.Frame(f, bg=BG)
        r2.pack(fill="x", padx=10, pady=2)
        self.lbl(r2, "Chapter", 9, False, True, DIM, width=8, anchor="w").pack(side="left")
        self.cur_item = ttk.Combobox(r2, width=62)      # editable: pick a chapter OR type free text
        self.cur_item.pack(side="left")
        r3 = tk.Frame(f, bg=BG)
        r3.pack(fill="x", padx=10, pady=(2, 2))
        self.lbl(r3, "Topic", 9, False, True, DIM, width=8, anchor="w").pack(side="left")
        self.cur_topic = ttk.Entry(r3, width=48)
        self.cur_topic.pack(side="left")
        ttk.Button(r3, text="SET", command=self.set_current).pack(side="left", padx=8)
        self.cur_status = self.lbl(f, "", 9, True, True, GREEN, anchor="w")
        self.cur_status.pack(fill="x", padx=10, pady=(2, 8))
        self.lbl(f, "COMPLETED TODAY", 11, True, True, CYAN).pack(anchor="w", padx=10, pady=(6, 2))
        r4 = tk.Frame(f, bg=BG)
        r4.pack(fill="x", padx=10, pady=2)
        self.done_entry = ttk.Entry(r4, width=58)
        self.done_entry.pack(side="left")
        self.done_entry.bind("<Return>", lambda e: self.mark_free_complete())
        ttk.Button(r4, text="MARK COMPLETE", command=self.mark_free_complete).pack(side="left", padx=8)
        ttk.Button(f, text="MARK CURRENT CHAPTER COMPLETE", command=self.mark_current_chapter).pack(anchor="w", padx=10, pady=4)
        self.done_list = tk.Listbox(f, bg=PANEL, fg=GREEN, selectbackground="#144a78", highlightthickness=0, bd=0,
                                    font=self.F(10, False, True), height=14)
        self.done_list.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        st = self.store.study
        self.cur_subject.set(st.get("subject") if st.get("subject") in subs else (OTHER_SUBJECT if st.get("subject") else ""))
        self.on_subject_change(initial=True)
        self.cur_item.set(st.get("topic", "") if st.get("item_id") else "")
        self.cur_topic.insert(0, "" if st.get("item_id") else st.get("topic", ""))
        self._apply_current(save=False)

    def _items_for_subject(self, subj):
        if subj == "Other SPOM":
            p = self.store.syl.paper("SPOM-OTHER")
            return [(i["id"], i["title"]) for i in p["items"]] if p else []
        for p in self.store.syl.papers:
            if p["short"] == subj:
                return [(i["id"], i["title"]) for i in p["items"]]
        return []

    def on_subject_change(self, initial=False):
        subj = self.cur_subject.get()
        self._item_map = dict((t, i) for i, t in self._items_for_subject(subj))
        self.cur_item.configure(values=list(self._item_map.keys()))
        if not initial:
            self.cur_item.set("")

    def set_current(self):
        self._apply_current(save=True)
        self.set_notice("Study focus set")

    def _apply_current(self, save=True):
        subj = self.cur_subject.get()
        item = self.cur_item.get().strip()
        topic = self.cur_topic.get().strip()
        item_id = self._item_map.get(item) if hasattr(self, "_item_map") else None
        shown = item if item_id else (" / ".join(x for x in (item, topic) if x))
        if item_id and topic:
            shown = f"{item}  -  {topic}"
        self.engine.subject = subj
        self.engine.topic = shown
        st = self.store.study
        st.update({"subject": subj, "topic": shown, "item_id": item_id})
        if save:
            save_study(self.store.day, st)
        self.cur_status.config(text=("NOW STUDYING:  " + (subj + "  >  " if subj else "") + shown) if (subj or shown)
                               else "Nothing selected yet - pick a subject and chapter, then SET")
        self.study_now.config(text=("NOW STUDYING:  " + (subj + "  >  " if subj else "") + shown)[:78] if (subj or shown) else "NOW STUDYING:  (not set)")

    def mark_free_complete(self):
        txt = self.done_entry.get().strip()
        if not txt:
            return
        self.store.mark_free_completed(self.cur_subject.get() or "", txt)
        self.done_entry.delete(0, "end")
        self.refresh_done_list()
        self.schedule_excel()

    def mark_current_chapter(self):
        item_id = self.store.study.get("item_id")
        if not item_id:
            self.set_notice("Pick a chapter from the dropdown (and press SET) first")
            return
        self.store.toggle_item(item_id, True)
        self.after_progress_change()

    def refresh_done_list(self):
        self.done_list.delete(0, "end")
        for c in self.store.study["completed"]:
            self.done_list.insert("end", f"{c.get('time','')[:5]}  [{c.get('subject','')}]  {c.get('item','')}")

    # ---------- goals checklist on the MONITOR tab
    def refresh_goals(self, force=False):
        day = self.store.day
        g = self.store.goals(day)
        co = self.store.carried_over()
        sig = (day, tuple((i["uid"], i["done"]) for i in g["items"]), g.get("target_hours"), len(co))
        if sig == self._goal_sig and not force:
            return
        self._goal_sig = sig
        for w in self.goal_inner.winfo_children():
            w.destroy()
        self._goal_vars = {}
        if not g["items"]:
            self.lbl(self.goal_inner, "No goals planned for today - open the PLAN tab to pick items.", 9, False, True,
                     DIM).pack(anchor="w", padx=6, pady=6)
        for it in g["items"]:
            var = self.tk.BooleanVar(value=it["done"])
            self._goal_vars[it["uid"]] = var
            text = it["title"] + ("   [carried over]" if it.get("carried_from") else "")
            if len(text) > 78:
                text = text[:75] + "..."
            cb = self.ttk.Checkbutton(self.goal_inner, text=text, variable=var,
                                      style="Done.TCheckbutton" if it["done"] else "Pend.TCheckbutton",
                                      command=lambda u=it["uid"]: self.on_goal_tick(u))
            cb.pack(anchor="w", padx=4)
        d, n = self.store.goal_counts(day)
        self.goal_count.config(text=f"{d} of {n} done", fg=GREEN if n and d == n else "#ffffff")
        if co:
            self.carry_lbl.config(text=f"{len(co)} unfinished from yesterday (carried over)")
            self.carry_frame.pack(fill="x", padx=10, before=self.goal_holder)
        else:
            self.carry_frame.pack_forget()

    def on_goal_tick(self, uid):
        var = self._goal_vars.get(uid)
        if var is None:
            return
        done = bool(var.get())
        self.store.toggle_goal(self.store.day, uid, done)
        if done:
            d, n = self.store.goal_counts()
            self.praise("all_goals" if n and d == n else "goal_done")
        self.after_progress_change()

    def after_progress_change(self, keep=None):
        self.refresh_goals(force=True)
        self.refresh_plan()
        self.refresh_syllabus()
        if keep and self.syl_tree.exists(keep):
            self.syl_tree.selection_set(keep)
            self.syl_tree.see(keep)
        self.refresh_done_list()
        self.draw_progress(self.prog_cv)
        self.schedule_excel()

    def refresh_all(self):
        self.refresh_goals(force=True)
        self.refresh_plan()
        self.refresh_syllabus()
        self.refresh_done_list()
        self.draw_progress(self.prog_cv)
        self._update_buttons()
        self._sens_text()

    # ---------- actions
    def _update_buttons(self):
        self.btn_beep.config(text=f"BEEP: {'OFF' if self.beeper.muted else 'ON'} (B)")
        self.btn_voice.config(text=f"VOICE: {'ON' if self.voice.enabled else 'OFF'} (V)")
        self.btn_mic.config(text=("MIC: " + ("ON" if (self.vctl is not None and self.vctl.enabled) else "OFF") + " (M)"))
        self.btn_pause.config(text=("RESUME (P)" if self.engine.paused else "PAUSE (P)"))
        self.sound_lbl.config(text=f"SOUND  beep {'MUTED' if self.beeper.muted else 'ON'}  |  {self.voice.status}",
                              fg=(RED if self.beeper.muted else GREEN))

    def toggle_beep(self):
        self.beeper.toggle()
        self._update_buttons()

    def toggle_voice(self):
        self.voice.toggle()
        self._update_buttons()

    def toggle_pause(self):
        self.engine.set_paused(not self.engine.paused, time.time())
        self._update_buttons()

    def on_sensitivity(self):
        name = self.sens_box.get()
        self.engine.set_sensitivity(name)
        self.settings["sensitivity"] = name
        save_settings(self.settings)
        self._sens_text()

    def _sens_text(self):
        e = self.engine
        self.sens_info.config(text=f"look-away > {e.yaw_limit} deg, look-up > {e.up_limit} deg, grace {e.grace}s")

    def recalibrate(self):
        self.engine.recalibrate(time.time())

    def set_notice(self, msg):
        self.notice.config(text=msg)

    def _on_key(self, e):
        w = self.root.focus_get()
        if w is not None and w.winfo_class() in ("Entry", "TEntry", "TCombobox", "TSpinbox", "Spinbox", "Text"):
            return
        k = (e.keysym or "").lower()
        if k == "q":
            self.quit()
        elif k == "p":
            self.toggle_pause()
        elif k == "c":
            self.recalibrate()
        elif k == "b":
            self.toggle_beep()
        elif k == "v":
            self.toggle_voice()
        elif k == "m":
            self.toggle_mic()

    # ---------- excel
    def schedule_excel(self, delay_ms=2500):
        if self._excel_pending_after is not None:
            return
        self._excel_pending_after = self.root.after(delay_ms, self._excel_kick)

    def _excel_kick(self):
        self._excel_pending_after = None
        self.excel_async()

    def excel_async(self):
        if self._excel_busy:
            return
        self._excel_busy = True
        try:                                   # flush the pending log row here (UI thread owns the engine), not in the worker
            self.engine._flush_bucket()
            self.engine.bucket_secs = 0.0
        except Exception:
            log_error("excel flush")

        def job():
            try:
                _, note = build_excel()
                self.excel_notice = note
            except Exception as e:  # noqa
                self.excel_notice = f"Excel update failed: {e}"
            finally:
                self._excel_busy = False
        threading.Thread(target=job, daemon=True).start()

    # ---------- main loop
    def tick(self):
        if not self.running:
            return
        t_start = time.time()
        self._next_delay = 15
        try:
            self._tick(t_start)
        except Exception:
            log_error("tick")                      # logged (throttled) - the loop keeps running either way
        finally:
            if self.running:
                self.root.after(max(1, int(self._next_delay)), self.tick)

    def _show_camera_lost(self, lost):
        msg = "lost" if lost else None
        if msg == self._cam_msg:
            return
        self._cam_msg = msg
        if lost:
            self.video.configure(text="CAMERA DISCONNECTED\nreconnecting automatically...\n(close other apps using it)",
                                 fg=RED, font=self.F(14, True, True), image="", compound="center")
            self._photo = None

    def _tick(self, t_start):
        now = t_start
        t = now - self.t0
        self.poll_voice()
        frame = self.source.read()
        if frame is None:
            self._show_camera_lost(self.source.lost())
            self._next_delay = 12
            return
        self._show_camera_lost(False)
        frame = cv2.flip(frame, 1) if getattr(self.source, "mirror", True) else frame
        h, w = frame.shape[:2]
        sc = min(VIDEO_MAX_H / h, 640.0 / w)
        if abs(sc - 1.0) > 0.01:
            frame = cv2.resize(frame, (int(w * sc), int(h * sc)))
            h, w = frame.shape[:2]
        faces, pose = None, None
        if self.landmarker is not None:
            try:
                faces = detect_faces(self.landmarker, frame, (now - self.t0) * 1000 + 1)
            except Exception:
                log_error("face detection")
                faces = None
        lm = faces[0] if faces else None
        if self.pose_override is not None:
            pose = self.pose_override
        elif lm is not None:
            pose = measure(lm, w, h)
        st = self.engine.step(now, pose)
        self._handle_alerts(st, now)
        hud = draw_hud(frame, lm if (pose is not None or self.pose_override is not None) else None, st, t,
                       praise=(self.praise_tag if now < self.praise_until else None))
        rgb = cv2.cvtColor(hud, cv2.COLOR_BGR2RGB)
        self._photo = self.ImageTk.PhotoImage(self.Image.fromarray(rgb))
        self.video.configure(image=self._photo, text="")
        if now - self._slow_ts > 0.25:
            self._slow_ts = now
            self.update_panels(st, now)
        self._fps_n += 1
        if now - self._fps_t >= 2.0:
            self.fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
        # cap at TARGET_FPS: wait out the rest of this frame's time slot
        self._next_delay = max(1, 1000 * FRAME_INTERVAL - (time.time() - t_start) * 1000)

    def _handle_alerts(self, st, now):
        if st.warning:
            if self.warned_since is None:
                self.warned_since = now
                self.last_voice_warn = now
                self.voice.say_key(st.state)
                self.last_beep = now
                if not self.voice.speaking:
                    self.beeper.beep()
            else:
                if now - self.last_beep >= BEEP_INTERVAL_SECONDS and not self.voice.speaking:
                    self.last_beep = now
                    self.beeper.beep()
                if now - self.last_voice_warn >= 28:
                    self.last_voice_warn = now
                    self.voice.say_key(st.state)
        else:
            if self.warned_since is not None and st.state == "focused":
                if now - self.warned_since >= 8 and now - self.last_praise > 60:
                    self.last_praise = now
                    self.voice.say_key("returned")
                self.warned_since = None
            elif st.state == "paused":
                pass
            else:
                self.warned_since = None

    def update_panels(self, st, now):
        eng = self.engine
        if self.store.roll_day() != getattr(self, "_day_seen", self.store.day):
            self.today_prev = 0.0
            self.refresh_all()
        self._day_seen = self.store.day
        state = st.state
        warn = st.warning
        flash = int(now * 3) % 2 == 0
        col = STATE_HEX.get(state, CYAN)
        if warn:
            col = RED if flash else "#ff8a95"
        self.state_lbl.config(text=state.upper(), fg=col)
        self.reason_lbl.config(text=(st.reason if st.reason else ""), fg=RED if warn else DIM)
        ctx = self.roast_ctx()
        if warn:
            self.sys_lbl.config(text=f"ALERT: FOCUS LOST   [ROAST LEVEL {ctx['level']}]", fg=RED if flash else "#ff8a95")
            self.banner.config(text=f"WARNING: FOCUS LOST - RETURN TO STUDY\nREASON: {st.reason.upper()}",
                               bg="#5a0a14" if flash else "#2a0409", fg="#ffffff")
        else:
            nominal = {"focused": ("SYSTEMS NOMINAL", GREEN), "paused": ("PAUSED", BLUE),
                       "calibrating": ("CALIBRATING", "#c58bff")}.get(state, ("SYSTEMS NOMINAL", GREEN))
            self.sys_lbl.config(text=nominal[0], fg=nominal[1])
            msg = {"focused": "FOCUS LOCKED  -  KEEP GOING", "paused": "PAUSED",
                   "calibrating": (st.reason if st.reason else "CALIBRATING - sit as you normally study")}.get(state, "")
            if now < self.praise_until and not st.warning:
                self.banner.config(text="\u2605 " + self.praise_text, bg="#3a2e08" if flash else "#08323a",
                                   fg=GOLD if flash else CYAN)
            else:
                self.banner.config(text=msg, bg=BG, fg=nominal[1])
        today_total = self.today_prev + eng.session_focus
        self.today_lbl.config(text=fmt(today_total))
        self.update_waste(ctx, now)
        self.check_praise(st, now)
        pct = 100 * eng.session_focus / eng.session_total if eng.session_total else 0
        self.sess_lbl.config(text=f"THIS SESSION  {fmt(eng.session_focus)}   ({pct:.0f}% of {fmt(eng.session_total)} at desk)")
        # target bar
        tgt = self.store.goals(self.store.day).get("target_hours")
        cv = self.target_cv
        cv.delete("all")
        if tgt:
            frac = today_total / (tgt * 3600)
            self.draw_bar(cv, 0, 3, 330, 14, frac, GREEN if frac >= 1 else BLUE)
            cv.create_text(340, 10, anchor="w", fill=TXT, font=self.F(9, True, True),
                           text=f"{today_total/3600:.1f}h of {tgt:g}h target  ({min(frac,9.99)*100:.0f}%)")
        else:
            cv.create_text(0, 10, anchor="w", fill=DIM, font=self.F(9, False, True),
                           text="no focus-hours target set (PLAN tab)")
        # timeline
        if self._slow_n % 4 == 1:              # the timeline gains one block per second
            tl = self.tl_cv
            tl.delete("all")
            recent = eng.timeline[-300:]
            for i, s in enumerate(recent):
                x = int(i * 600 / 300)
                tl.create_rectangle(x, 0, x + 2, 22, fill=TL_HEX.get(s, "#333"), outline="")
        # gauges
        gc = self.gauge_cv
        gc.delete("all")
        m = st.metrics
        yl, ul = eng.yaw_limit, eng.up_limit
        specs = [("HEAD TURN", m[1] if m else 0, -70, 70, -yl * HEAD_YAW_ALONE_FACTOR, yl * HEAD_YAW_ALONE_FACTOR, "{:+.0f}°"),
                 ("EYE GAZE (sideways)", m[3] if m else 0, -50, 50, -yl, yl, "{:+.0f}°"),
                 ("LOOK TOTAL (head+eyes)", m[5] if m else 0, -70, 70, -yl, yl, "{:+.0f}°"),
                 ("HEAD TILT (pitch)", m[0] if m else 0, -80, 40, -PITCH_DOWN_LIMIT_DEG, ul, "{:+.0f}°"),
                 ("EYES (EAR)", m[2] if m else 0, 0.05, 0.4, eng.ear_closed, 0.4, "{:.2f}")]
        for gi, (name, val, lo, hi, oklo, okhi, f) in enumerate(specs):
            y = 2 + gi * 21
            gc.create_text(0, y + 8, anchor="w", text=name, fill=DIM, font=self.F(8, False, True))
            x0, x1 = 170, 520
            sx = lambda v: x0 + (max(lo, min(hi, v)) - lo) / (hi - lo) * (x1 - x0)
            gc.create_rectangle(x0, y + 3, x1, y + 14, fill="#10243b", outline=EDGE)
            gc.create_rectangle(sx(oklo), y + 3, sx(okhi), y + 14, fill="#0b4a55", outline="")
            if m:
                bad = not (oklo <= val <= okhi)
                gc.create_oval(sx(val) - 6, y + 2, sx(val) + 6, y + 15, fill=(AMBER if bad and gi < 4 else "#ffffff"),
                               outline=CYAN)
                gc.create_text(x1 + 12, y + 8, anchor="w", text=f.format(val), fill=TXT, font=self.F(9, True, True))
        # goals / carry / progress counts refresh cheaply (and only ~1x per second)
        self._slow_n = getattr(self, "_slow_n", 0) + 1
        if self._slow_n % 4 == 1:
            self.refresh_goals()
            self.draw_progress(self.prog_cv)
        note = self.excel_notice
        if note:
            self.notice.config(text="! " + note, fg=AMBER)
        elif self.notice.cget("text").startswith("!"):
            self.notice.config(text="", fg=DIM)
        self._update_buttons()
        self.draw_voice_strip(now)
        if now >= self._excel_due:
            self._excel_due = now + EXCEL_REFRESH_SECONDS
            self.excel_async()

    # ---------- shutdown
    def quit(self):
        if not self.running:
            return
        self.running = False
        self.save_window()
        try:
            self.root.withdraw()
        except Exception:
            pass
        try:
            if self.vctl is not None:
                self.vctl.close()
        except Exception:
            log_error("quit: voice control")
        try:
            shutdown(self.engine, self.source, self.landmarker, self.voice, speak=True)
        except Exception:
            log_error("quit: shutdown")
        try:
            self.root.destroy()
        except Exception:
            pass

    def start(self):
        self.root.after(50, self.tick)
        self.root.after(1500, lambda: self.voice.say_key("greeting"))
        co = self.store.carried_over()
        if co:
            self.root.after(6500, lambda: self.voice.say_key("carried"))

    # ---------- VOICE COMMANDS ("Jarvis, ...")
    def reply(self, text, speak=True, force=False):
        self.vc_reply = text
        self.vc_reply_t = time.time()
        if text:
            log_voice("REPLY", text)
        if speak and text:
            self.voice.say(text, force=force)

    def toggle_mic(self):
        if self.vctl is None:
            self.set_notice("Voice commands are off for this run (started with --no-mic)")
            return
        on = self.vctl.toggle()
        self.settings["mic"] = on
        save_settings(self.settings)
        self._update_buttons()

    def poll_voice(self):
        vc = self.vctl
        if vc is None:
            return
        p = self.pending
        if p and not p["asked"] and time.time() - p["t"] > 2.2:      # no number volunteered: ask out loud
            p["asked"] = True
            self.reply("Which chapter, sir?")
            vc.expect_number(NUMBER_WINDOW_SECONDS + 2)
        n = 0
        while n < 4:
            try:
                kind, text, intent, args = vc.events.get_nowait()
            except Exception:
                break
            n += 1
            self.vc_heard, self.vc_heard_t, self.vc_kind = text, time.time(), kind
            if kind == "number":
                self.finish_pending(args["n"])
            elif kind == "cancel":
                self.pending = None
                self.reply("Cancelled.", speak=False)
            elif kind == "number_timeout":
                if self.pending:
                    self.pending = None
                    self.reply("No chapter number heard - say \"Jarvis, start studying ...\" again.", speak=False)
            elif kind == "cmd":
                try:
                    self.exec_intent(intent, args)
                except Exception as e:  # noqa
                    self.reply(f"Sorry {USER_NAME}, that command failed.", speak=False)
                    log_voice("ERROR", text, intent, args, "exec failed: " + repr(e)[:160])
                    print("Voice command error:", repr(e)[:200])
            elif kind == "unknown":
                self.reply(f"Sorry {USER_NAME}, I did not catch that.", speak=False)

    def _current_paper_id(self):
        sid = self.store.study.get("item_id")
        if sid in self.store.syl.paper_of:
            return self.store.syl.paper_of[sid]["id"]
        subj = self.store.study.get("subject") or self.cur_subject.get()
        return next((p["id"] for p in self.store.syl.papers if p["short"] == subj), None)

    def finish_pending(self, n):
        p, self.pending = self.pending, None
        if not p:
            self.reply(f"I heard {n}, but no chapter was waiting.", speak=False)
            return
        paper = self.store.syl.paper(p["paper"])
        max_n = sum(1 for i in paper["items"] if i.get("kind") in ("chapter", "case")) if paper else 0
        ch = resolve_chapter(n, max_n)
        log_voice("CHAPTER", "", p["intent"], {"paper": p["paper"], "heard": n, "chapter": ch, "max": max_n})
        if ch is None:
            self.reply(f"{paper['short'] if paper else 'That paper'} has no chapter {n}.", speak=False)
            return
        self.exec_intent(p["intent"], {"paper": p["paper"], "chapter": ch, "item": None})

    def _find_item(self, paper_id, chapter):
        if not paper_id:
            sid = self.store.study.get("item_id")
            paper_id = self.store.syl.paper_of[sid]["id"] if sid in self.store.syl.paper_of else None
            if not paper_id:      # no chapter selected yet: fall back to the current subject
                subj = self.store.study.get("subject") or self.cur_subject.get()
                paper_id = next((p["id"] for p in self.store.syl.papers if p["short"] == subj), None)
        if not paper_id or chapter is None:
            return paper_id, None
        return paper_id, self.store.syl.item.get(f"{paper_id}-{int(chapter):02d}")

    def _focus_numbers(self):
        eng = self.engine
        focus = self.today_prev + eng.session_focus
        waste = getattr(self, "_prev_waste", 0.0) + sum(eng.totals.get(k, 0.0) for k in WASTE_STATES)
        return focus, waste

    def roast_ctx(self):
        """Today's real numbers for the {placeholders} in roast / praise / verdict lines."""
        focus, waste = self._focus_numbers()
        d, n = self.store.goal_counts()
        ctx = build_ctx(self.store.day, focus, waste, focus + waste, self.engine.subject or "", d, n,
                        self._warn_prev + self.engine.warn_count, self.settings.get("exam_date"))
        ctx["streak_min"] = int(self.engine.streak_secs // 60)
        return ctx

    # ---------- time wasted counter, grade, praise
    def update_waste(self, ctx, now):
        focus, waste = self._focus_numbers()
        col = AMBER if ctx["wasted_min"] < ROAST_L2_WASTED_MIN else RED
        if ctx["wasted_min"] < 3:
            col = GREEN
        self.waste_lbl.config(text=fmt(waste), fg=col)
        self.waste_info.config(text=f"~{ctx['chapters_equiv']} ch lost | {ctx['warnings']} warn | L{ctx['level']}")
        g = ctx["grade"]
        self.grade_lbl.config(text=f"GRADE {g if g != '-' else '--'}", fg=GRADE_HEX.get(g, DIM))
        if self.engine.warn_count != self._wc_seen:
            self._wc_seen = self.engine.warn_count
            self.store.study["warnings"] = self._warn_prev + self._wc_seen
            save_study(self.store.day, self.store.study)

    def praise(self, key, speak=True, **kw):
        """Gold/cyan banner + chime (respects beep mute) + spoken line."""
        text = self.voice.pick(key, **kw)
        if not text:
            return ""
        now = time.time()
        self.praise_text, self.praise_tag = text, PRAISE_TAGS.get(key, "WELL DONE")
        self.praise_until = now + 9.0
        self.beeper.chime()
        if speak:
            self.voice.say(text)
        return text

    def _mark_praised(self, k):
        done = self.store.study.setdefault("praised", [])
        if k not in done:
            done.append(k)
            save_study(self.store.day, self.store.study)

    def check_praise(self, st, now):
        eng = self.engine
        if st.warning or st.state in ("paused", "calibrating"):
            return
        if eng.streak_secs < 60:
            self._streak_flags.clear()
        if eng.streak_secs >= 3000 and 50 not in self._streak_flags:
            self._streak_flags.update((25, 50))
            self.praise("streak_50")
            return
        if eng.streak_secs >= 1500 and 25 not in self._streak_flags:
            self._streak_flags.add(25)
            self.praise("streak_25")
            return
        praised = self.store.study.get("praised", [])
        if (eng.session_total >= 1200 and eng.session_focus / eng.session_total > 0.80 and "high_focus" not in praised):
            self._mark_praised("high_focus")
            self.praise("high_focus", pct=int(100 * eng.session_focus / eng.session_total))
            return
        focus_today = self.today_prev + eng.session_focus
        if self._best_prev > 0 and focus_today > self._best_prev and focus_today >= 1800 and "personal_best" not in praised:
            self._mark_praised("personal_best")
            self.praise("personal_best", focus=spoken_duration(focus_today))

    def _exam_days(self):
        try:
            d = dt.date.fromisoformat(self.settings.get("exam_date", ""))
            return (d - dt.date.today()).days
        except Exception:
            return None

    def next_goal_text(self):
        for it in self.store.goals(self.store.day)["items"]:
            if not it["done"]:
                return it["title"]
        for p in self.store.syl.papers:
            for it in p["items"]:
                if it.get("kind") in ("chapter", "case") and not self.store.prog.is_done(it["id"]):
                    return f"{p['short']}: {it['title']}"
        return ""

    def status_text(self):
        focus, waste = self._focus_numbers()
        d, n = self.store.goal_counts()
        s = f"{USER_NAME}, you have focused for {spoken_duration(focus)} today."
        if waste >= 60:
            s += f" Distracted or away for {spoken_duration(waste)}."
        if n:
            s += f" {d} of {n} goals done."
        days = self._exam_days()
        if days is not None and days > 0:
            s += f" About {days} days to the exam."
        return s

    def exec_intent(self, intent, a):
        now = time.time()
        if not (intent == "start_study" and a.get("need_chapter")):
            self.pending = None
        eng, settings = self.engine, self.settings
        if intent == "pause" or intent == "resume":
            want = intent == "pause"
            if eng.paused != want:
                self.toggle_pause()
            self.reply("Tracking paused." if want else "Resuming. Back to the books.")
        elif intent == "recalibrate":
            self.recalibrate()
            self.reply("Recalibrating. Sit as you normally study.")
        elif intent in ("mute", "unmute"):
            if self.beeper.muted != (intent == "mute"):
                self.toggle_beep()
            self.reply("Beep muted." if intent == "mute" else "Beep restored.")
        elif intent == "voice_off":
            self.voice.enabled = False
            self.voice.stop()
            self.voice._set_status()
            self.reply("Voice off. Warnings will be silent.", speak=False)
        elif intent == "voice_on":
            self.voice.enabled = True
            self.voice._set_status()
            self.reply("Voice online.", force=True)
        elif intent in ("roast_on", "roast_off"):
            settings["roast"] = intent == "roast_on"
            save_settings(settings)
            self.reply("Roasts enabled. Brace yourself." if settings["roast"] else "Roasts disabled. How dull.")
        elif intent in ("clean_on", "clean_off"):
            settings["clean_mode"] = intent == "clean_on"
            save_settings(settings)
            self.reply("Clean mode on. I shall be polite." if settings["clean_mode"] else "Clean mode off.")
        elif intent == "sensitivity":
            self.sens_box.set(a["level"])
            self.on_sensitivity()
            self.reply(f"Sensitivity set to {a['level']}.")
        elif intent == "stop_listening":
            self.reply("Going to sleep. Press M to wake the microphone.", speak=True)
            self.vctl.set_enabled(False)
            settings["mic"] = False
            save_settings(settings)
        elif intent == "status":
            self.reply(self.status_text())
        elif intent == "whats_next":
            nxt = self.next_goal_text()
            self.reply(f"Your next goal is {nxt}." if nxt else f"Everything is ticked off, {USER_NAME}. Remarkable.")
        elif intent == "roast_me":
            self.vc_reply = "(roast)"
            self.voice.say_key("distracted", force=True)
        elif intent == "motivate":
            self.vc_reply = "(motivation)"
            self.voice.say_key("motivate", force=True)
        elif intent == "report":
            ctx = self.roast_ctx()
            verdict = verdict_for(self.voice.lines, ctx, clean=bool(settings.get("clean_mode")))
            self.reply(self.status_text() + " " + verdict)
            self.excel_async()
        elif intent == "start_study" and a.get("need_chapter"):
            pid = a.get("paper") or self._current_paper_id()
            paper = self.store.syl.paper(pid) if pid else None
            if not paper:
                self.reply(f"Which subject, {USER_NAME}?", speak=False)
                return
            self.pending = {"intent": "start_study", "paper": pid, "t": now, "asked": False}
            self.reply(f"{paper['short']} - which chapter? Say a number.", speak=False)
            if self.vctl is not None:
                self.vctl.expect_number()
        elif intent == "start_study":
            pid, item = self._find_item(a.get("paper"), a.get("chapter"))
            if a.get("item") and a["item"] in self.store.syl.item:
                item = self.store.syl.item[a["item"]]
                pid = self.store.syl.paper_of[a["item"]]["id"]
            paper = self.store.syl.paper(pid) if pid else None
            if not paper:
                self.reply(f"Which subject, {USER_NAME}?", speak=False)
                return
            self.cur_subject.set(paper["short"])
            self.on_subject_change()
            if a.get("chapter") is not None and item is None:
                self.reply(f"I could not find chapter {a['chapter']} in {paper['short']}.", speak=False)
            if item is not None:
                self.cur_item.set(item["title"])
                self.cur_topic.delete(0, "end")
            self._apply_current(save=True)
            self.reply(f"Now studying {paper['short']}" + (f", {item['title']}." if item else "."))
        elif intent in ("mark_complete", "add_goal"):
            pid, item = self._find_item(a.get("paper"), a.get("chapter"))
            if item is None and intent == "mark_complete" and a.get("chapter") is None:
                sid = self.store.study.get("item_id")
                item = self.store.syl.item.get(sid) if sid else None
            if item is None:
                self.reply(f"Which chapter, {USER_NAME}? Say, for example, mark chapter five complete.", speak=True)
                return
            if intent == "mark_complete":
                self.store.toggle_item(item["id"], True)
                self.after_progress_change()
                self.reply(f"Marked complete: {item['title']}.", speak=False)
                d, n = self.store.goal_counts()
                self.praise("all_goals" if n and d == n else "goal_done")
            else:
                e = self.store.add_syllabus_goal(self.store.day, item["id"])
                self.after_progress_change()
                self.reply(f"Added to today's goals: {item['title']}." if e else "That is already in today's plan.")

    def draw_voice_strip(self, now):
        cv = self.vc_cv
        cv.delete("all")
        vc = self.vctl
        cv.create_rectangle(0, 0, 640, 52, outline=EDGE, fill=PANEL)
        cv.create_text(8, 10, anchor="w", text="VOICE LINK", fill=CYAN, font=self.F(9, True, True))
        if vc is None:
            cv.create_text(100, 10, anchor="w", text="disabled (--no-mic)", fill=DIM, font=self.F(8, False, True))
            return
        st = vc.status
        awake = vc.awake() and vc.enabled
        col = GREEN if awake else (DIM if (not vc.enabled or vc.available is False) else CYAN)
        cv.create_text(100, 10, anchor="w", text=st.upper(), fill=col, font=self.F(8, True, True))
        # mic level bars
        lvl = vc.level if vc.enabled else 0.0
        for i in range(12):
            on = lvl * 12 > i
            cv.create_rectangle(560 + i * 6, 16 - (i // 2) - 4, 564 + i * 6, 16, fill=(GREEN if on else "#10243b"), outline="")
        heard = vc.partial or self.vc_heard
        age = now - self.vc_heard_t
        kind = getattr(self, "vc_kind", "")
        if heard and (vc.partial or age < 12):
            if vc.partial:
                label, colr = "HEARING: " + heard, DIM
            elif kind == "unknown":
                label, colr = f"HEARD: {heard} (not understood)", AMBER
            elif kind == "ignored":
                label, colr = f"HEARD (no 'Jarvis'): {heard}", DIM
            elif kind == "heard":
                label, colr = f"HEARD: {heard} ... waiting for the command", GREEN
            else:
                label, colr = "HEARD: " + heard, TXT
            cv.create_text(8, 28, anchor="w", text=label[:90], fill=colr, font=self.F(8, False, True))
        elif vc.enabled and vc.available:
            cv.create_text(8, 28, anchor="w", text=f"say \"{WAKE_WORD.title()}, start studying valuation chapter four\"",
                           fill=DIM, font=self.F(8, False, True))
        if self.pending:
            pp = self.store.syl.paper(self.pending["paper"])
            cv.create_text(8, 42, anchor="w", fill=AMBER, font=self.F(8, True, True),
                           text=f"WHICH CHAPTER?  {pp['short'] if pp else ''}  - say the number, or pick it in the STUDY tab"[:96])
        elif self.vc_reply and now - self.vc_reply_t < 20:
            cv.create_text(8, 42, anchor="w", text=("JARVIS: " + self.vc_reply)[:84], fill=CYAN, font=self.F(8, False, True))


# ======================================================================
#  SHUTDOWN + CLI
# ======================================================================
def shutdown(engine, source, landmarker, voice=None, speak=False):
    engine.close()
    try:
        source.release()
    except Exception:
        pass
    try:
        if landmarker is not None:
            landmarker.close()
    except Exception:
        pass
    path, note = build_excel()
    if note:
        print("Excel:", note)
    elif path:
        print("Excel updated:", path)
    print(f"\nThis session you focused for {fmt(engine.session_focus)}.")
    report(today_str())
    if voice is not None and speak and voice.enabled and voice.available is not False and engine.session_total > 60:
        try:
            ctx = day_report_ctx(today_str())
            text = verdict_for(voice.lines, ctx, clean=bool(voice.settings.get("clean_mode")))
        except Exception:
            text = ""
        if text:
            voice.say(text)
            voice.wait_idle(18)


def track_headless(beeper, voice):
    cap = CameraSource()
    if not cap.opened_at_start:
        print("Camera not available yet - will keep trying (close other apps using it).")
    landmarker = load_landmarker()
    store = Store()
    eng = Engine(LogWriter())
    st0 = store.study
    eng.subject, eng.topic = st0.get("subject", ""), st0.get("topic", "")
    base_warns, warns_seen = int(st0.get("warnings", 0)), 0
    if voice is not None:
        voice.ctx_fn = lambda: dict(day_report_ctx(store.day, store), subject=speakable_subject(eng.subject))
    print("Tracking... press Ctrl+C to stop.")
    t0 = time.time()
    last_beep = 0
    last_excel = time.time()
    try:
        while True:
            frame = cap.read()
            if frame is None:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if h > VIDEO_MAX_H:
                frame = cv2.resize(frame, (int(w * VIDEO_MAX_H / h), VIDEO_MAX_H))
                h, w = frame.shape[:2]
            faces = detect_faces(landmarker, frame, (time.time() - t0) * 1000 + 1)
            pose = measure(faces[0], w, h) if faces else None
            now = time.time()
            st = eng.step(now, pose)
            if eng.warn_count != warns_seen:
                warns_seen = eng.warn_count
                st0["warnings"] = base_warns + warns_seen
                save_study(store.day, st0)
            if st.warning and now - last_beep >= BEEP_INTERVAL_SECONDS:
                last_beep = now
                beeper.beep()
                if voice is not None:
                    voice.say_key(st.state)
            if now - last_excel > EXCEL_REFRESH_SECONDS:
                last_excel = now
                build_excel()
            time.sleep(FRAME_INTERVAL)
    except KeyboardInterrupt:
        pass
    finally:
        shutdown(eng, cap, landmarker, voice, speak=False)


def run_ui(args):
    try:
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk
    except ImportError as e:
        sys.exit(f"The window needs tkinter and Pillow ({e}). Try:  python -m pip install pillow   "
                 f"or run with --no-window.")
    root = tk.Tk()
    install_crash_logging(root)
    splash = make_splash(tk, root)
    step = splash[1] if splash else (lambda msg: None)
    try:
        step("Opening the camera...")
        source = CameraSource()
        if not source.opened_at_start:
            print("Camera not available yet - will keep trying (close other apps using it).")
        step("Loading the face model...")
        landmarker = load_landmarker()
        step("Loading your syllabus and logs...")
        store = Store()
        settings = load_settings()
        step("Starting the voice engines (first start takes a few seconds)...")
        voice = Voice(enabled=not args.no_voice, settings=settings)
        vctl = None
        register_syllabus(store.syl)
        if not args.no_mic:
            vctl = VoiceControl(voice, enabled=bool(settings.get("mic", True)))
        beeper = Beeper(muted=args.mute)
        engine = Engine(LogWriter())
        step("Building the window...")
        root.withdraw()
        app = App(root, source, landmarker, store, beeper, voice, engine, tk, ttk, ImageTk, Image, vctl=vctl)
    finally:
        if splash:
            splash[0].destroy()
    root.deiconify()
    app.start()
    root.mainloop()


def make_splash(tk, root):
    """Small 'loading' window shown while the camera, face model and voices start. Returns (window, set_text)."""
    try:
        w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.configure(bg="#050b14", highlightthickness=2, highlightbackground="#00e5ff")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w.geometry(f"520x150+{(sw - 520) // 2}+{(sh - 150) // 2}")
        tk.Label(w, text="J.A.R.V.I.S.  FOCUS MONITOR", bg="#050b14", fg="#00e5ff",
                 font=("Consolas", 18, "bold")).pack(pady=(26, 6))
        lab = tk.Label(w, text="Starting up...", bg="#050b14", fg="#8fb3d1", font=("Consolas", 10))
        lab.pack()
        root.withdraw()
        w.update()

        def set_text(msg):
            try:
                lab.config(text=msg)
                w.update()
            except Exception:
                pass
        return w, set_text
    except Exception:
        return None


def main():
    global USER_NAME
    ap = argparse.ArgumentParser(description="J.A.R.V.I.S. Focus Monitor - webcam focus tracker")
    ap.add_argument("--report", nargs="?", const=today_str(), metavar="YYYY-MM-DD",
                    help="print the summary for a day (default today) and exit")
    ap.add_argument("--excel", action="store_true", help="rebuild FocusLog.xlsx from all logs and exit")
    ap.add_argument("--no-window", action="store_true", help="track without the window (Ctrl+C to stop)")
    ap.add_argument("--mute", action="store_true", help="start with the warning beep switched off")
    ap.add_argument("--no-voice", action="store_true", help="start with the spoken (Piper) voice switched off")
    ap.add_argument("--no-mic", action="store_true", help="disable voice commands (no microphone use)")
    ap.add_argument("--name", help=f"name used in spoken lines (default {USER_NAME})")
    args = ap.parse_args()
    install_crash_logging()
    if args.name:
        USER_NAME = args.name
    if args.report:
        report(args.report)
    elif args.excel:
        path, note = build_excel()
        print(f"Excel written: {path}" if path else "Excel not written")
        if note:
            print("Note:", note)
    elif args.no_window:
        track_headless(Beeper(muted=args.mute), None if args.no_voice else Voice(settings=load_settings()))
    else:
        run_ui(args)


if __name__ == "__main__":
    main()
