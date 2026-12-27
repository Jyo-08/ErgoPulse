# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for cross-platform ErgoPulse desktop bundles.

Build commands:
  pip install pyinstaller
  pyinstaller ergopulse.spec

Outputs:
  - macOS:   dist/ErgoPulse.app
  - Windows: dist/ErgoPulse/ErgoPulse.exe
  - Linux:   dist/ErgoPulse/ErgoPulse
"""

import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [("hand_landmarker.task", ".")]
datas += collect_data_files("mediapipe", include_py_files=False)
binaries = collect_dynamic_libs("mediapipe")

hiddenimports = [
    "mediapipe.tasks.python.vision",
    "mediapipe.tasks.python.core",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ErgoPulse",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ErgoPulse",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="ErgoPulse.app",
        bundle_identifier="com.ergopulse.desktop",
        info_plist={
            "CFBundleDisplayName": "ErgoPulse",
            "CFBundleShortVersionString": "1.0.0",
            "NSCameraUsageDescription": (
                "ErgoPulse processes webcam frames strictly in memory to track hand and "
                "wrist posture locally. No images or videos are ever saved or uploaded."
            ),
        },
    )
