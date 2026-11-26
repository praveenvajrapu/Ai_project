# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['main_app.py'],
    pathex=[],
    binaries=[],
    datas=[('gesture_model.pkl', '.'), ('models/gesture_model.pkl', 'models'), ('config.json', '.'), ('hand_landmarker.task', '.'), ('assets/application_logo.png', 'assets'), ('SampleFolders', 'SampleFolders')],
    hiddenimports=['sklearn', 'sklearn.ensemble', 'sklearn.tree', 'mediapipe', 'cv2', 'PIL', 'joblib', 'utils'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='GestureFolder',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['icon.ico'],
)
