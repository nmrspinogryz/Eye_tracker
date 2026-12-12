"""Webcam gaze tracking with click training, event detection and focus monitoring.

    config.py   all tunable constants, grouped by THEORY section

    core/       the mathematics, no user interface (docs/THEORY.md)
        representation  1  eye images as vectors
        mapping         2  kernel ridge regression to the screen
        filtering       3  One Euro smoothing
        events          4  fixations, saccades, blinks, away
        focus           5  focus features, automatic baseline, risk, reminder
        pipeline           chains 1-5 for each camera frame and click

    ui/         Qt windows and the webcam thread
        app                control panel and entry point
        camera             webcam -> FaceMesh landmarks -> eye observations
        calibration        quick calibration (THEORY 2.1b)
        overlay         6  heatmap, arrows and reminder
"""
