# PyInstaller build file. From the repository root:
#     .venv\Scripts\python -m PyInstaller packaging\GazeTracker.spec
# Produces dist\GazeTracker\GazeTracker.exe (a folder app; copy or zip the whole folder).
import os

ROOT = os.path.dirname(SPECPATH)  # SPECPATH is this file's folder, set by PyInstaller

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt", "**/*.pbtxt"])
hiddenimports = collect_submodules("mediapipe.python.solutions")

a = Analysis(
    [os.path.join(ROOT, "gaze_tracker.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "IPython", "pytest", "scipy", "jax", "tensorflow", "torch"],
    noarchive=False,
)
# PyQt5 ships an old Microsoft C++ runtime (14.26) that MediaPipe cannot initialise
# with ("DLL initialization routine failed"). Bundle this computer's newer runtime
# instead, both next to the exe and in Qt's folder. Newer versions are compatible.
RUNTIME = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
a.binaries = [b for b in a.binaries if os.path.basename(b[0]).lower() not in RUNTIME]
for name in RUNTIME:
    source = os.path.join(system32, name)
    if os.path.exists(source):
        a.binaries.append((name, source, "BINARY"))
        a.binaries.append((os.path.join("PyQt5", "Qt5", "bin", name), source, "BINARY"))

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GazeTracker",
    icon=os.path.join(SPECPATH, "icon.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="GazeTracker", upx=False)
