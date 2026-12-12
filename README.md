# Gaze Tracker

Gaze Tracker uses your webcam to estimate where you are looking on the screen. It shows a soft,
see-through marker where you are looking, over everything else, and can remind you when your
gaze pattern suggests you have lost focus. Everything runs on your own computer, and no video is
saved or sent anywhere.

**[Download for Windows](https://github.com/nmrspinogryz/Eye_tracker/releases/latest/download/GazeTracker-Windows.zip)** (about 170 MB) ·
[all versions](https://github.com/nmrspinogryz/Eye_tracker/releases)

> This is an experimental project. Webcam gaze tracking is approximate (a few centimetres on
> screen), and the focus reminder has not been tested in a user study.

---

## What you need

- A Windows 10 or 11 computer
- A webcam, ideally centred above the screen
- Even light on your face

You don't need to install Python or anything else.

## Install

1. **Download** [GazeTracker-Windows.zip](https://github.com/nmrspinogryz/Eye_tracker/releases/latest/download/GazeTracker-Windows.zip).
2. **Unzip it.** Right-click the zip, choose **Extract All…**, and pick a folder you will
   remember, such as `Documents`. Keep the whole `GazeTracker` folder together: the app needs
   the `_internal` folder next to it.
3. **Start** `GazeTracker.exe` inside that folder.

The first time, Windows may show **"Windows protected your PC"**, because the app is not
digitally signed. Click **More info**, then **Run anyway**. Windows only asks once.

## First run: quick calibration (optional, about 1 minute)

When the app first sees your eyes, it asks whether you want to calibrate. Calibration is
optional, but it gives the best accuracy straight away.

- **Calibrate now:** the screen dims and a dot appears. Follow it with your eyes as it steps
  across the screen row by row, about two steps a second. A faint ring shows where it goes
  next. Keep your head still and look at the centre of each dot. Blinking normally is fine.
  When it finishes, tracking starts, and the control panel shows how accurate the
  calibration was. Press **Esc** to stop early.
- **Later:** the tracker learns from your clicks instead (see below). It starts tracking
  after about 12 clicks spread over the screen.

You can calibrate any time with **Quick calibration**, for example after moving your chair.

## Everyday use

Use your computer as usual. A soft, pale-green area with no outline shows where you have
been looking in the last moment. It stays calm while you hold your gaze, stretches along
a line as you read, and fades over to a new spot when you look elsewhere. Small arrows show
which way your eyes have been moving. Nothing on the overlay blocks clicks or typing.

You can switch the marker in the control panel: **Soft area**, **Heatmap** (a fuller colour
wash of where you looked in the last few seconds) or **None**. The choice resets to Soft
area each time the app starts. Use the **Opacity** slider to make it more see-through or
stronger; settings reset when the app restarts.

**It keeps learning from your clicks.** When you click something you are usually looking at
it, so every left click teaches the tracker a little more. Look at what you click. Clicks
made without looking are detected and ignored. A small ring flashes at the cursor: green
means the click was used, grey means your eyes weren't visible.

**Focus reminders.** For the first few minutes the app learns your usual gaze pattern. After
that, if your eyes keep jumping around the screen or keep looking away for about 15 seconds,
a short message appears at the top of the screen with a soft beep. It appears at most once
every 2 minutes.

### The control panel

| Part | What it does |
|---|---|
| Camera preview | Your webcam picture with the detected eyes outlined. Green: eyes tracked. Orange: eyes closed or too small. Red: no face found. |
| Eye patches | The two small eye images the tracker compares |
| **Gaze marker** | Soft area, Heatmap or None |
| **Opacity** | How strongly the marker is coloured, from 5% (barely visible) to 60%. Each marker keeps its own setting. |
| **Show arrows** | Turns the movement arrows on or off |
| **Quick calibration** | Runs the 1-minute calibration again |
| **Reset training** | Forgets all calibration and clicks, and starts over |
| **Stop camera** / **Start camera** | Pauses tracking and turns the webcam off |
| **Quit** | Closes the app |

## Tips for better tracking

- Sit about an arm's length from the screen, with the webcam centred above it.
- Light your face from the front. A bright window behind you makes tracking much worse.
- Keep your head roughly where it was during calibration. If you move your chair or
  change your posture a lot, run **Quick calibration** again.
- Glasses usually work. Strong reflections on the lenses can make tracking worse.
- Left and right are tracked better than up and down, which is normal for webcams.

## Troubleshooting

| Problem | What to try |
|---|---|
| "Windows protected your PC" | Click **More info**, then **Run anyway** |
| Black camera preview, or "Could not open webcam" | Close other apps using the camera (Teams, Zoom, the browser). Check **Settings → Privacy & security → Camera → Let desktop apps access your camera**. |
| It picks the wrong camera (for example an infrared face-login camera) | Open the `GazeTracker` folder, click the address bar, type `cmd` and press Enter, then run `GazeTracker.exe --camera 1` (try `2` if needed) |
| Nothing happens for a few seconds after starting | Normal: the face-tracking model takes a moment to load the first time |
| The marker is off to one side | Run **Quick calibration** again, keep your head still, and look straight at each circle |
| Calibration doesn't start, or isn't offered | The app can't see your eyes: check the preview, the light and that your face is in the picture. You can always start it with **Quick calibration**. |
| The marker is on the wrong monitor | It only covers your main display. Set the monitor you want as the main display in Windows display settings. |

## Privacy

- Camera images are processed in memory on your computer and are never saved or sent anywhere.
- The app writes no files and needs no internet connection.
- Closing the app, or pressing **Stop camera**, turns the webcam off.

## Uninstall

Delete the `GazeTracker` folder. The app doesn't install anything else.

## Limitations

- It's experimental. Accuracy depends on your webcam, lighting, glasses and how still
  you sit, and is typically a few centimetres on screen. That's enough to see which part of
  the screen you're looking at, but not which word you're reading.
- The focus reminder is based on gaze *patterns* that reading research links to
  mind-wandering (longer dwells, more blinks, less following of lines of text). It does not
  measure attention, and it has not been tested in a study.
- It only covers the main display, and only runs on Windows.

---

## How it works

Each eye is cut out of the webcam picture, aligned using the eye corners and turned into a
1,024-number vector that doesn't change with lighting. A kernel ridge regression model,
trained from the calibration and your clicks, maps that vector to a point on the screen. The
estimate is smoothed and split into fixations, saccades, blinks and looking away, and these
are compared with your own usual pattern to judge focus.

The full mathematics, with every formula the code uses and the proofs, is in
**[docs/THEORY.md](docs/THEORY.md)**.

## For developers

**Run from source** (needs Windows and **Python 3.12**; MediaPipe's face mesh does not
support newer versions): double-click `run.bat`. The first time, it creates a `.venv` folder
and installs the requirements; after that it just starts the app. Or by hand:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\gaze_tracker.py
```

**Build the exe:**

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller packaging\GazeTracker.spec --noconfirm
```

This produces `dist\GazeTracker\GazeTracker.exe` in about 10 minutes. Zip the whole
`dist\GazeTracker` folder to share it. The build file bundles the computer's Microsoft C++
runtime, because the older one that ships with PyQt5 stops MediaPipe from loading.

**Settings.** Every tunable constant is in `gazetrack/config.py`, grouped by section of
THEORY.md. For example, `AREA_MAX_OPACITY` and `HEATMAP_MAX_OPACITY` set the starting
opacity, `HEATMAP_COLORS` and `ARROW_RGBA` control the overlay's colours, `MARKER_DEFAULT` sets the marker shown at start, and `CALIBRATION_GRID`
and `CALIBRATION_CENTRE_DENSITY` control the calibration grid.

**Code layout:**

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
        overlay.py           gaze marker (soft area or heatmap), arrows, reminder    (THEORY 6)
docs/THEORY.md               the mathematics, with every formula the code uses
packaging/                   building the Windows exe (GazeTracker.spec, icon)
```
