# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = []
binaries += collect_dynamic_libs('onnxruntime')


a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=[
        ('models/cropguard_model.onnx', 'models'),
        ('models/metadata.json', 'models'),
        ('assets/cropguard_icon.ico', 'assets'),
        ('models/confusion_matrix.png', 'models'),
        ('models/model_comparison.png', 'models'),
        ('models/per_class_f1.png', 'models'),
        ('models/spray_confusion_matrix.png', 'models'),
        ('models/training_curves.png', 'models'),
    ],
    hiddenimports=['onnxruntime', 'serial.tools.list_ports', 'openpyxl'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'timm', 'matplotlib', 'sklearn', 'scipy', 'tensorflow', 'tkinter', 'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineQuick', 'PySide6.QtQuick', 'PySide6.QtQml', 'PySide6.QtPdf', 'PySide6.QtPdfWidgets', 'PySide6.Qt3DCore', 'PySide6.QtMultimedia', 'PySide6.QtSql', 'PySide6.QtNetwork', 'PySide6.QtCharts'],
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
    name='CropGuardAI',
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
    icon=['assets/cropguard_icon.ico'],
)
