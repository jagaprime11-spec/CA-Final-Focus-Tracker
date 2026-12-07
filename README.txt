J.A.R.V.I.S. FOCUS MONITOR  -  CA Final focus tracker (for Jaga)
==================================================================

RUN
  Open a terminal in this folder and run:
      python focus_tracker.py

OTHER COMMANDS
  python focus_tracker.py --mute          start with the warning beep off
  python focus_tracker.py --no-voice      start with the spoken voice off
  python focus_tracker.py --no-mic        no voice commands (microphone never opened)
  python focus_tracker.py --report        today's text summary (no camera)
  python focus_tracker.py --report 2026-11-20
  python focus_tracker.py --excel         rebuild FocusLog.xlsx now (no camera)
  python focus_tracker.py --no-window     track with no window (Ctrl+C to stop)
  python focus_tracker.py --name Jaga     name used in spoken lines (default Jaga)

KEYS  (click the window first; keys are ignored while you type in a text box)
  C  recalibrate (sit how you normally study, ~3 seconds)
  P  pause / resume
  B  beep on / off        V  voice on / off        M  microphone (voice commands) on / off
  Q  quit (or close the window)

WHAT COUNTS AS FOCUS
  Looking down at books and writing is NORMAL studying - never flagged.
  Detection uses head turn + where your EYES point (iris tracking), so a glance
  sideways with only the eyes is caught too, and a slight head turn while the eyes
  stay on the page is not.  A WARNING (flashing red + beep + spoken line) fires for:
  looking sideways, looking up/away, leaving the desk (grace period; 20 s if you were
  bent over a book), or dozing off (eyes shut ~4 s with head level, or head drooping
  + eyes shut > 12 s).
  SENSITIVITY dropdown (saved in settings.json):
      Low     look-away > 35 deg, look-up > 25 deg, grace 5 s
      Normal  look-away > 25 deg, look-up > 15 deg, grace 3 s   (default)
      Strict  look-away > 18 deg, look-up > 10 deg, grace 2 s
  Press C (recalibrate) while sitting how you normally study; a calibration taken while
  turned away is rejected automatically.  More numbers at the top of focus_tracker.py.

TABS
  MONITOR    live status, focused-today timer, goal target bar, last-5-min timeline,
             gauges, today's goal checklist, syllabus progress bars
  PLAN       plan Today / Tomorrow: pick chapters, RTP/MTP/PYQP or free-text tasks,
             set a focus-hours target. Unfinished goals from yesterday show as
             "carried over" with one-click MOVE TO TODAY.
  SYLLABUS   every CA Final paper > chapter/item with DONE / PENDING, progress bars,
             filters (paper, type, pending only). Double-click / Space toggles complete.
  STUDY LOG  pick what you are studying now (paper > chapter, or Other + free text),
             type what you finished and MARK COMPLETE; list of today's completed items.
  Ticking a goal that is a syllabus chapter also completes it in the syllabus, and vice versa.

FILES (all in this folder)
  FocusLog.xlsx            rebuilt from ALL logs: on quit, every 5 min, and on every tick/mark-complete.
                           Sheets: Daily Summary (+chart), Subject Time, Completed, Daily Goals,
                           Syllabus Progress, Session Log.
                           If Excel has it open, FocusLog_pending.xlsx is written and retried.
  syllabus.json            the full syllabus (edit to add/rename items; auto-created if missing)
  syllabus_progress.json   your completed items + dates (survives restarts)
  roasts.json              the spoken/on-screen lines (edit freely, {name} = your name)
  focus_logs\              YYYY-MM-DD.csv, study_YYYY-MM-DD.json, goals_YYYY-MM-DD.json
  voices\                  Piper voice (en_GB-alan-medium, downloaded once, works offline)
  face_landmarker.task     face model (downloaded once)

VOICE (spoken lines)
  Offline neural British-male voice. Default: Kokoro (bm_george, kokoro-onnx, int8 model
  ~120 MB in voices\kokoro, downloaded once). Fallback: Piper alan (voices\*.onnx).
  If neither works the app stays silent (beep still works).
  Lines are synthesised on the CPU: a new line can take a few seconds to start; spoken lines
  are cached in voices\cache and common ones are pre-rendered while idle, so they play
  instantly after the first time.
  Roasts on/off and "clean mode" (polite warnings) live in settings.json and can be
  switched by voice.  Edit roasts.json to change the lines ({name} = your name).

VOICE COMMANDS  (microphone, fully offline - Vosk small English-India model in voices\vosk)
  Say "Jarvis" then the command (in one breath, or "Jarvis ..." and the command next).
  The mic shows in the VOICE LINK strip under the camera (what it heard + JARVIS reply).
  Jarvis ignores everything said without the wake word, and ignores its own voice.
  M or "Jarvis, stop listening" turns the mic off; --no-mic never opens it.
      Jarvis, pause  /  resume
      Jarvis, recalibrate
      Jarvis, mute the beep  /  unmute            (or "beep off" / "beep on")
      Jarvis, voice off  /  voice on  (or "be quiet")
      Jarvis, roast off  /  roast on
      Jarvis, clean mode on  /  clean mode off
      Jarvis, sensitivity low | normal | strict
      Jarvis, start studying valuation chapter four     (also: start / starting / study / studying / learn /
              learning / begin / switch to / now / open / read; chapter / chap; digits or number words)
              - paper only:      "start studying audit"            (aliases: financial reporting, ef ar, AFM, S F M,
                                  audit, direct tax / income tax / tax, indirect tax / GST / customs, IBS / case study,
                                  law / corporate law / set A, costing / SCPM / set B, valuation / set C,
                                  digital / D E C / set D)
              - chapter only:    "start studying chapter four"     (uses the paper you are on now)
              - chapter title:   "start studying transfer pricing" / "business valuation" / "valuation standards" /
                                  "Ind AS one one six"  (fuzzy match on the syllabus chapter titles)
      Jarvis, mark it complete   /  mark chapter five complete  /  mark valuation chapter four done
      Jarvis, add goal audit chapter three               (adds it to today's plan)
      Jarvis, status  (or "how long have I focused today")  - focused time, distracted time,
              goals done, days to exam
      Jarvis, what's next                                (next unfinished goal)
      Jarvis, roast me   /  motivate me
      Jarvis, report  (or "end the day")                 - status + verdict, refreshes Excel
  The mic is auto-gained (quiet mics are scaled up to about -6 dBFS, max x20) before recognition, and a garbled
  wake word ("job is start studying audit") is accepted when a clear command follows.
  CHAPTER NUMBER FOLLOW-UP: the mic often splits "Jarvis, start studying valuation chapter ... four" at your
  pause. If the paper is understood but the chapter number is missing, Jarvis shows "WHICH CHAPTER?" in the
  VOICE LINK strip, asks "Which chapter, sir?" out loud after ~2 s, and for 12 s listens ONLY for a number
  (no "Jarvis" needed): say "four" / "chapter four" / "fourth". "cancel" or "never mind" aborts. Look-alikes
  (for, fore, floor, far, fur, board, forty...) are understood, and a number that does not exist in that paper
  ("forty" in a 6-chapter paper) is read as the nearest real one (four). No voice? Pick the chapter in the STUDY tab.
  DEBUGGING: focus_logs\voice_log.txt records every phrase heard, whether it had the wake word, the meaning
  (intent + arguments), the raw mic peak and the gain used, and Jarvis's reply. The VOICE LINK strip shows
  "HEARD: ... (not understood)" / "HEARD (no 'Jarvis'): ..." so you can see what the mic actually picked up.
  settings.json "wake_required": set to false to also accept an unmistakable start-study / mark-complete /
  add-goal command with no "Jarvis" at all (more convenient, a little more prone to false triggers).
  Exam date for the day-count is in settings.json ("exam_date", currently an approximate
  2027-05-01 - set the real one when ICAI publishes it).

RELIABILITY
  focus_logs\error_log.txt   full tracebacks of any error (main thread, background threads, window callbacks);
                             focus_logs\fault_log.txt = native crashes. Send me these if something misbehaves.
  The camera is read on its own thread at ~15 frames/s (lower CPU) and reconnects by itself if it is unplugged
  or another app grabs it - the window shows CAMERA DISCONNECTED meanwhile. If the mic is unplugged it re-scans
  and reconnects. If the day's CSV is open in Excel, rows are kept in memory and written when it is closed.
  A "loading" splash shows while the camera, face model and voices start. The window remembers its size and
  position (settings.json "window").

ROASTS, PRAISE, GRADES
  Roast level escalates with TODAY's wasted time (distracted + away + drowsy) and warning count:
      Level 1  default                          mild nudges
      Level 2  15+ min wasted or 4+ warnings    sharp sarcasm
      Level 3  40+ min wasted or 8+ warnings    brutal, strong language (never slurs, never family/body)
  Clean mode (settings.json "clean_mode", or "Jarvis, clean mode on") swaps every level for polite lines.
  "Jarvis, roast off" silences warning voice lines. Lines quote real stats: minutes wasted, focus %,
  days to exam, current subject, goals left, and wasted time as chapters (~90 min each).
  MONITOR tab: TIME WASTED TODAY counter (+ chapters lost, warnings, roast level) and live GRADE.
  Praise (gold/cyan banner + rising chime that obeys the beep mute + spoken line): 25-minute and 50-minute
  unbroken focus streaks, goal done, all goals done, session focus > 80% (once a day), personal best day.
  END-OF-DAY GRADE (--report, on quit, "Jarvis, report", and Excel Daily Summary Grade + Verdict columns):
      S  >=85% focus and >=6 h     A  >=75%     B  >=60%     C  >=45%     F  below
      All planned goals done = one grade up (never to S); under half done = one grade down.
      Under 10 minutes tracked = no grade.  S/A get praise, C/F get roasted.
  roasts.json is versioned ("version": 3). An older/unversioned file is upgraded automatically: new
  defaults are merged in, lines you added yourself are kept, the old file is saved as roasts_v<N>_backup.json.
  Once the file is at the current version it is yours: edit or delete lines freely.

settings.json   sensitivity, exam_date, roast, clean_mode, mic (auto-created)

INSTALL (already done on this PC)
  python -m pip install opencv-python mediapipe numpy pillow openpyxl piper-tts kokoro-onnx soundfile sounddevice vosk
  (kokoro-onnx declares Python < 3.14; on 3.14 add --ignore-requires-python - it imports and runs fine)
