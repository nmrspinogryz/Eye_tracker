"""Webcam gaze tracking with click training, event detection, reading and focus models.

Each module implements one section of docs/THEORY.md:
    representation  1  eye images as vectors
    mapping         2  kernel ridge regression to the screen
    filtering       3  One Euro smoothing
    events          4  fixations, saccades, blinks, away
    reading         5  next-fixation prediction
    focus           6  focus features, baseline, lapse risk and trend
    recording       7  session files for offline analysis
    analysis        8  offline checks: geometry, slow features, prediction
"""
