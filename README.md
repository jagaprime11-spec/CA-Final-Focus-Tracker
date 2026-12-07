# J.A.R.V.I.S. Focus Monitor

A webcam-based focus tracker for CA Final exam preparation. It watches you study, tells you off when you drift, logs every minute of focused time, and tracks your progress through the CA Final syllabus. Everything runs **offline** on your own PC.

Built with Python, MediaPipe, OpenCV and Tkinter, with spoken warnings and hands-free voice commands.

---

## Features

- **Live focus detection**: classifies you every second as `focused`, `distracted`, `drowsy`, `away` or `paused`.
- **Study-friendly**: looking down at books and writing is treated as normal studying and never flagged.
- **Head + eye tracking**: uses head pose plus iris tracking, so an eyes-only sideways glance is caught while a slight head turn with eyes on the page is not.
- **Warnings**: flashing red banner, repeating beep and a spoken line.
- **Spoken "JARVIS" voice**: offline neural British-male voice (Kokoro, with Piper as fallback). Roasts escalate through three levels with your wasted time; clean mode gives polite lines instead.
- **Voice commands**: say "Jarvis, start studying valuation chapter four", "mark it complete", "status", "pause" and more (offline speech recognition with Vosk).
- **Syllabus dashboard**: every CA Final paper and chapter with DONE/PENDING status, progress bars and filters.
- **Daily planner**: plan Today/Tomorrow, set a focus-hours target, and carry over unfinished goals.
- **Study log**: record what you studied and mark it complete.
- **Daily grade (S/A/B/C/F)** with praise for focus streaks and a verdict at end of day.
- **Excel report**: `FocusLog.xlsx` is rebuilt automatically from all logs.
- **Reliable**: auto-reconnects the camera and mic, and writes full error logs.

---

## How focus is detected

1. **Face landmarks**: MediaPipe FaceLandmarker finds about 478 face points per frame, including both irises.
2. **Head pose**: six landmarks are matched to a 3D face model with OpenCV `solvePnP` to get pitch and yaw in degrees.
3. **Eye closure**: the formula is `EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2·‖p1−p4‖)`. Eyes count as closed when EAR drops below 0.65 × your own calibrated open-eye EAR.
4. **Eye gaze**: the formula is `gaze_yaw = (gaze_x − baseline_x) × 110`, where `gaze_x` is the iris position across the eye. Total look direction is head yaw plus gaze yaw.
5. **Calibration**: the first ~3 seconds set your personal baseline. A calibration taken while turned away is rejected automatically.
6. **Smoothing**: the formula is `α = 1 − exp(−Δt / τ)` with τ = 0.15 s, so detection reacts quickly without jitter.

### Sensitivity presets

| Preset | Look-away | Look-up | Grace period |
|--------|-----------|---------|--------------|
| Low    | > 35°     | > 25°   | 5 s          |
| Normal | > 25°     | > 15°   | 3 s          |
| Strict | > 18°     | > 10°   | 2 s          |

### Daily grade

The formula is `focus % = focus_seconds / tracked_seconds × 100`.

| Grade | Requirement |
|-------|-------------|
| S | ≥ 85% and ≥ 6 h focused |
| A | ≥ 75% |
| B | ≥ 60% |
| C | ≥ 45% |
| F | below 45% |

All planned goals done moves you up one grade (never to S). Under half done moves you down one. Under 10 minutes tracked gives no grade.

---

## Requirements

- **Windows 10/11** (beeps and audio playback use `winsound`; camera uses DirectShow)
- **Python 3.10+** (tested on Python 3.14)
- A webcam and, for voice commands, a microphone

### Install

```bash
python -m pip install opencv-python mediapipe numpy pillow openpyxl piper-tts kokoro-onnx soundfile sounddevice vosk
```

> `kokoro-onnx` declares Python < 3.14. On Python 3.14 add `--ignore-requires-python`; it imports and runs fine.

On first run, the app downloads its models once, then works offline.

---

## Usage

```bash
python focus_tracker.py
```

| Command | What it does |
|---|---|
| `python focus_tracker.py --mute` | Start with the warning beep off |
| `python focus_tracker.py --no-voice` | Start with the spoken voice off |
| `python focus_tracker.py --no-mic` | No voice commands (microphone never opened) |
| `python focus_tracker.py --report` | Today's text summary (no camera) |
| `python focus_tracker.py --report 2026-11-20` | Summary for a specific day |
| `python focus_tracker.py --excel` | Rebuild `FocusLog.xlsx` now |
| `python focus_tracker.py --no-window` | Track with no window (Ctrl+C to stop) |
| `python focus_tracker.py --name Jaga` | Name used in spoken lines |

### Keyboard shortcuts

Click the window first. Keys are ignored while typing in a text box.

| Key | Action |
|---|---|
| `C` | Recalibrate (sit how you normally study) |
| `P` | Pause / resume |
| `B` | Beep on / off |
| `V` | Voice on / off |
| `M` | Microphone on / off |
| `Q` | Quit |

### Voice commands

Say **"Jarvis"** followed by a command:

- `pause` / `resume`, `recalibrate`
- `mute the beep` / `unmute`, `voice off` / `voice on`
- `roast off` / `roast on`, `clean mode on` / `off`
- `sensitivity low | normal | strict`
- `start studying <paper> chapter <number>`
- `mark it complete`, `add goal <chapter>`
- `status`, `what's next`, `roast me`, `motivate me`, `report`

If the chapter number is missed, Jarvis asks "Which chapter, sir?" and listens for just the number.

---

## Interface

| Tab | Purpose |
|---|---|
| **MONITOR** | Live camera, status, focused-today timer, goal bar, 5-minute timeline, gauges, goal checklist |
| **PLAN** | Plan Today/Tomorrow, set a focus-hours target, one-click carry-over |
| **SYLLABUS** | All papers and chapters with DONE/PENDING and filters |
| **STUDY LOG** | Choose what you're studying, record and mark items complete |

---

## Project structure

```
FocusTracker/
├── focus_tracker.py            # the whole application
├── focus_tracker_v1_backup.py  # original first version
├── README.txt
├── settings.json               # sensitivity, exam date, roast/clean mode, mic, window size
├── roasts.json                 # all spoken and on-screen lines ({name} = your name)
├── syllabus.json               # CA Final syllabus (editable)
├── syllabus_progress.json      # completed items and dates
├── FocusLog.xlsx               # auto-generated report
├── face_landmarker.task        # MediaPipe face model
├── focus_logs/                 # daily CSVs, study/goal JSONs, voice and error logs
└── voices/
    ├── kokoro/                 # Kokoro speech model and voice pack
    ├── vosk/                   # Vosk speech recognition model
    ├── cache/                  # cached spoken lines (.wav)
    └── en_GB-alan-medium.onnx  # Piper fallback voice
```

### Excel report

`FocusLog.xlsx` is rebuilt on quit, every 5 minutes, and on every tick or mark-complete. Sheets: Daily Summary (with chart), Subject Time, Completed, Daily Goals, Syllabus Progress and Session Log. If Excel has the file open, `FocusLog_pending.xlsx` is written and retried.

---

## Tech stack

| Library | Used for |
|---|---|
| OpenCV | Camera capture, head pose, HUD drawing |
| MediaPipe | Face and iris landmarks |
| NumPy | Pose, gaze and calibration maths |
| Pillow | Showing frames in Tkinter |
| Tkinter | Desktop interface |
| openpyxl | Excel report and chart |
| Kokoro (kokoro-onnx) | Main text-to-speech voice |
| Piper (piper-tts) | Fallback text-to-speech voice |
| Vosk | Offline speech recognition |
| sounddevice / soundfile | Microphone input and WAV output |

### Models and assets

| Asset | Size | Source |
|---|---|---|
| `face_landmarker.task` | ~4 MB | Google MediaPipe |
| Kokoro `kokoro-v1.0.int8.onnx` + `voices-v1.0.bin` | ~116 MB | kokoro-onnx releases (GitHub) |
| Piper `en_GB-alan-medium` | ~61 MB | rhasspy/piper-voices (Hugging Face) |
| Vosk `vosk-model-small-en-in-0.4` | ~55 MB | alphacephei.com |

---

## Configuration

- **`settings.json`**: sensitivity, `exam_date`, `roast`, `clean_mode`, `mic`, `wake_required`, window size and position.
- **`roasts.json`**: edit any line; `{name}`, `{days_left}` and other placeholders are filled with real stats. The file is versioned and upgraded automatically, keeping lines you added.
- **`syllabus.json`**: add, rename or remove papers and chapters.
- **Tuning numbers** are at the top of `focus_tracker.py` (angle limits, grace times, drowsiness timers).

Set `exam_date` in `settings.json` to your real exam date.

---

## Troubleshooting

- **Errors:** check `focus_logs/error_log.txt` (tracebacks) and `focus_logs/fault_log.txt` (native crashes).
- **Voice commands not working:** check `focus_logs/voice_log.txt` to see what the mic actually heard.
- **Camera unavailable:** close other apps using it; the window shows CAMERA DISCONNECTED and keeps retrying.
- **Excel file locked:** `FocusLog_pending.xlsx` is written until you close the original.

---

## Credits

Built with the help of the Grok AI assistant. Uses MediaPipe, OpenCV, Kokoro, Piper and Vosk; see each project for its licence.
