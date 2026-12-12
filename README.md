# Webcam Gaze Heatmap

A Windows prototype that estimates screen gaze from a webcam and draws a translucent,
click-through heatmap and movement arrows over the primary display. From the gaze it
detects fixations, saccades, blinks and looking away, and watches for patterns that
suggest your focus is drifting, with a reminder when it persists.

Camera frames are processed locally and never saved.

The mathematics, with every formula the code uses, is in [docs/THEORY.md](docs/THEORY.md).

## Setup

Needs Windows and **Python 3.12**. MediaPipe's face mesh was removed in newer MediaPipe
releases, and the older ones have no wheels for Python 3.13+. Install Python from
python.org with the "py launcher" option ticked.

**Easiest:** double-click `run.bat`. The first time, it creates a `.venv` folder and
installs the requirements (needs internet once); afterwards it just starts the tracker.
Or by hand, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\gaze_tracker.py
```

Nothing is tied to one computer:

- It picks the first working colour webcam, skipping infrared face-login cameras. To choose another: `run.bat --camera 1`.
- It covers the primary screen at its current resolution and display scaling, and follows it if that changes. Training then restarts, since old click positions no longer match.
- Nothing is written to disk.

## Using it

**1. Quick calibration (about 55 s).** As soon as your eyes are detected, the screen dims
and a circle steps across an even 14 × 9 grid (126 spots), row by row in a snake pattern,
about two steps per second. Follow it with your eyes and keep your head still. A faint ring
shows where it goes next. Press **Quick calibration**
to run it again (for example after moving your seat), or Esc to skip it.

**Then keep clicking.** When you click, you are almost always looking at the cursor, so
each left click pairs what your eyes looked like (in the 0.35 s before it) with the cursor
position. These pairs refine the calibration over time.

- Use the computer normally and **look at what you click**. Spread clicks around the screen: the tracker only knows regions you have clicked in.
- Without calibration, tracking starts after 12 well-spread clicks and becomes reliable after roughly 50–100. A green ring at the cursor means the click was used; grey means your eyes were not visible.
- Clicks made without looking are detected and ignored. Newer clicks count more, so it adapts if you move. After a big change (new seat, new room), use **Reset training**.

**2. Study.** The control panel shows the **camera preview** with the eye detection drawn
on (the region sampled from each eye, the eye corners and lids, and the irises; green means
the eyes are used, orange closed, red no face found) and the **eye patches**: the two small,
normalised eye images the model actually compares.

Focus is judged against your own usual pattern, learned automatically from your last
10 minutes of tracking. Once it has 2 minutes of data, a reminder appears if your gaze
pattern stays unusually restless or away for 15 s (at most every 2 minutes).

## Appearance

The heatmap uses muted colours (teal, sage, soft sand) and never gets more than 25%
opaque, so text underneath stays readable. Arrows appear only where you have been
looking. To adjust, edit `gazetrack/config.py`: `HEATMAP_MAX_OPACITY`, `HEATMAP_COLORS`,
`ARROW_RGBA`. All other tunable constants are there too, grouped by section of
THEORY.md.

## Code layout

```
gaze_tracker.py, run.bat     start the app
requirements.txt             Python packages (needs Python 3.12)
gazetrack/
    config.py                every tunable constant, grouped by THEORY section
    core/                    the mathematics, no user interface
        representation.py    eye images -> aligned, normalised 1024-number vectors   (THEORY 1)
        mapping.py           kernel ridge regression from vectors to the screen      (THEORY 2)
        filtering.py         One Euro smoothing                                      (THEORY 3)
        events.py            fixations, saccades, blinks, away periods               (THEORY 4)
        focus.py             focus features, automatic baseline, risk, reminder      (THEORY 5)
        pipeline.py          the whole chain for each camera frame and click
    ui/                      Qt windows and the webcam thread
        app.py               control panel and entry point
        camera.py            webcam -> face landmarks -> eye vectors
        calibration.py       quick calibration                                       (THEORY 2.1b)
        overlay.py           heatmap, arrows, reminder                               (THEORY 6)
docs/THEORY.md               the mathematics, with every formula the code uses
packaging/                   building the Windows exe (GazeTracker.spec, icon)
```

## Building the exe

From this folder, with the `.venv` set up:

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller packaging\GazeTracker.spec --noconfirm
```

This produces `dist\GazeTracker\GazeTracker.exe` (about 10 minutes). Copy or zip the whole
`dist\GazeTracker` folder: the exe needs the `_internal` folder next to it. The build file
bundles this computer's Microsoft C++ runtime, because the older one shipped with PyQt5 stops
MediaPipe from loading.

## Limitations

This is an experimental, approximate gaze estimator, not a medical, diagnostic or
dependable attention tracker.

- Webcam gaze depends on camera placement, lighting, glasses and head movement. Typical accuracy is a few centimetres on screen, so individual words are below its resolution: what it calls a fixation is a cluster of word fixations.
- The focus risk measures gaze *patterns*. Its assumptions (longer dwells, more blinks and less line-following when the mind wanders) come from reading research and are hypotheses, not facts about you.
- Only the primary display is covered. It runs on Windows only.
