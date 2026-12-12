# Webcam Gaze Heatmap

A Windows prototype that estimates screen gaze from a webcam and draws a translucent,
click-through heatmap and movement arrows over the primary display. From the gaze it
detects fixations, saccades, blinks and looking away. It then predicts where your next
fixation will land while you read, and watches for patterns that suggest your focus is
drifting: a gentle cue when drift looks likely soon, a reminder when it persists.

Camera frames are processed locally. Nothing is saved unless you press **Record session**,
and recordings stay on your computer.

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
- Settings and recordings are stored per user in `%APPDATA%\GazeTracker`.

## Using it

**1. Train by clicking.** There is no separate calibration. When you click, you are
almost always looking at the cursor, so each left click pairs what your eyes looked like
(in the 0.35 s before it) with the cursor position.

- Use the computer normally and **look at what you click**. Spread clicks around the screen: the tracker only knows regions you have clicked in.
- Tracking starts after 12 well-spread clicks and becomes reliable after roughly 50–100. A green ring at the cursor means the click was used; grey means your eyes were not visible.
- Clicks made without looking are detected and ignored. Newer clicks count more, so it adapts if you move. After a big change (new seat, new room), use **Reset training**.

**2. Learn your focus baseline.** Click **Learn my focus (2 min)** and study normally.
This records your own focused pattern and fixes the fixation radius used to measure it
(both are saved). Until then, default values are used.

**3. Study.** The control panel shows:

- **Focus risk**: how far your recent gaze pattern is from your focused baseline, from five features over the last 30 s (big jumps, time away, dwell duration, blinks, share of line-following moves). It turns orange above the threshold.
- **Reading model**: how much of your movement follows lines of text, and how well it predicts your next fixation compared with "stay put". Tick **Show predicted next fixation** to see the prediction as a faint dashed ring.

When the risk is rising fast enough to cross the threshold within about 10 s, a soft ring
marks **where you were last reading** (no sound). If the risk stays above the threshold for
15 s, a reminder appears (at most every 2 minutes).

**4. Tell it when you drift (optional, for research).** Press **I drifted** or
**Ctrl+Alt+M** whenever you notice your mind wandered. Combined with **Record session**,
this lets the analysis test whether the risk score really rises *before* you notice.

## Analysing a recording

Press **Record session**, use the tracker, then **Stop recording**. Double-click
`analyse.bat` (or run `analyse.bat <session folder>`). It writes `analysis\report.md` and
figures into the session folder, testing the assumptions behind the model on your own data:

| Section | Question |
|---|---|
| 1 Geometry | Does eye-image distance grow with gaze distance, and over what range? |
| 2 Slow features | Do the slowest-changing directions in the eye images, found without any labels, line up with gaze? |
| 3 Newton | How fast does frame-by-frame extrapolation error grow with order, compared with the theory? |
| 4 Events | How long are your dwells, which moves do you make, and how good is the next-fixation prediction? |
| 5 Focus | Does the risk score rise before your "I drifted" reports? |

## Appearance

The heatmap uses muted colours (teal, sage, soft sand) and never gets more than 25%
opaque, so text underneath stays readable. Arrows appear only where you have been
looking. To adjust, edit `gazetrack/config.py`: `HEATMAP_MAX_OPACITY`, `HEATMAP_COLORS`,
`ARROW_RGBA`. All other tunable constants are there too, grouped by section of
THEORY.md.

## Code layout

| Path | Contents |
|---|---|
| `gaze_tracker.py`, `run.bat` | start the app |
| `gazetrack/representation.py` | eye images → aligned, normalised 1024-number vectors |
| `gazetrack/mapping.py` | kernel ridge regression from vectors to screen positions |
| `gazetrack/filtering.py` | One Euro smoothing |
| `gazetrack/events.py` | fixations, saccades, blinks, away periods |
| `gazetrack/reading.py` | next-fixation prediction |
| `gazetrack/focus.py` | focus features, baseline, risk, trend, cues and reminders |
| `gazetrack/pipeline.py` | the whole chain, without any UI |
| `gazetrack/camera.py`, `overlay.py`, `app.py` | webcam thread, overlay, control panel |
| `gazetrack/recording.py`, `analysis/`, `analyse.bat` | session files and offline analysis |
| `gazetrack/simulation.py` | synthetic eyes and reader, for tests |
| `tests/` | `.venv\Scripts\python -m unittest discover -s tests -t .` |

## Limitations

This is an experimental, approximate gaze estimator, not a medical, diagnostic or
dependable attention tracker.

- Webcam gaze depends on camera placement, lighting, glasses and head movement. Typical accuracy is a few centimetres on screen, so individual words are below its resolution: what it calls a fixation is a cluster of word fixations.
- The focus risk measures gaze *patterns*. Its assumptions (longer dwells, more blinks and less line-following when the mind wanders) come from reading research and are only hypotheses for you until a recording with self-reports supports them.
- The results quoted in THEORY.md come from simulated eyes, not people.
- Only the primary display is covered. It runs on Windows only.
