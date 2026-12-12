# Webcam Gaze Heatmap

A Windows prototype that estimates screen gaze from a webcam, then draws a
translucent, click-through heatmap and movement vectors over the primary
display. It keeps only the last five seconds of estimates. Camera frames are
processed locally and are not saved.

## Setup

Needs Windows and **Python 3.12** (MediaPipe's face mesh was removed in newer
MediaPipe, whose older versions have no wheels for Python 3.13+). Install it
from python.org with the "py launcher" option ticked.

**Easiest:** double-click `run.bat`. The first time, it creates a `.venv`
folder and installs the requirements (needs internet once); afterwards it
just starts the tracker. Or by hand, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\gaze_tracker.py
```

Nothing is tied to one computer: it picks the first working colour webcam
(skipping infrared face-login cameras), uses whatever resolution it offers,
covers the primary screen at its current resolution and display scaling, and
follows it if that changes (training then restarts, since click positions no
longer match). To choose a different webcam: `run.bat --camera 1`.
Focus settings are stored per user in `%APPDATA%\GazeTracker`.

### Appearance

The heatmap uses calm, muted colours (teal, sage, soft sand) and never gets
more than 25% opaque, so text underneath stays readable. Arrows appear only
where you have been looking. To adjust, edit near the top of `gaze_tracker.py`:
`HEATMAP_MAX_OPACITY` (0–1), `HEATMAP_COLORS` and `ARROW_COLOR`.

Allow webcam access if Windows asks. There is no separate calibration: the
tracker learns from your **left clicks**. When you click, you are almost always
looking at the cursor, so each click pairs what your eyes looked like (in the
0.35 s before it) with the cursor position.

1. Use the computer normally and **look at what you click**. Spread the clicks
   around the screen (corners, edges, middle): it only knows regions you have
   clicked in.
2. It starts tracking after 12 well-spread clicks, but becomes reliable after
   roughly 50–100. Every later click keeps refining it. A green ring at the
   cursor means a click was learned from; grey means it was skipped because
   your eyes were not visible.
3. Clicks made without looking (e.g. clicking "Next" while reading elsewhere)
   are detected and ignored.
4. Newer clicks count more, so it adapts gradually if you move. After a big
   change (new seat, new room) use **Reset training** to re-learn quickly.

### How it works

MediaPipe only *locates* the eyes. Each eye is cropped from the camera image,
rotated level and scaled using its corners, shrunk to 32×16 grey pixels and
brightness-normalised. A weight map emphasises the eye opening, where the iris
moves, over skin and brows. Both eyes give 1024 numbers per frame.

These pixel vectors are mapped to the screen by **kernel ridge regression**:
a new frame is compared with the frames recorded at your past clicks, and the
estimate is a learned, similarity-weighted blend of those click positions. The
similarity scale and smoothing strength are re-chosen after every click by
leave-one-out error. A frame unlike anything seen while clicking (e.g. looking
far away) gives no estimate and counts as "away".

### Focus reminders

Once tracking, the control panel shows a live **Focus** line. It measures
gaze *movement*, which works even though the absolute gaze position is only
approximate (a constant offset does not change the distance between
fixations). Over the last 30 seconds it counts:

- **big jumps/min**: jumps across more than a quarter of the screen, not
  counting the sweep back to the next line when reading;
- **away**: time with your eyes out of view or your gaze well off the screen.

If either stays above its limit for 15 seconds, you get a reminder (at most
one every 2 minutes). Click **Learn my focus (2 min)** and study normally to
set the limits from your own focused pattern; they are saved to
`focus_baseline.json` and reused next time.

Use **Reset training** if your camera, seating position, lighting, or display
changes a lot. **Stop camera** pauses capture; **Quit** exits and removes the overlay.

## Limitations

This is an experimental, approximate gaze estimator—not a medical, diagnostic,
or dependable attention tracker. Webcam gaze depends on camera placement,
lighting, glasses, head movement, and calibration quality. The heatmap is a
relative density visualization, not a statistically calibrated probability.
The reminder is triggered by sustained dispersion in recent gaze estimates; it
can be wrong and should not be used to judge attention or productivity. The
prototype overlays only the primary display.
