"""Build standalone Windows executable (CropGuardAI.exe) with custom icon, DirectML GPU ONNX,
fused dual-backbone model, and embedded FYP evaluation charts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"


def main() -> None:
    onnx_path = MODELS_DIR / "cropguard_model.onnx"
    meta_path = MODELS_DIR / "metadata.json"
    ico_path = ASSETS_DIR / "cropguard_icon.ico"
    if not onnx_path.exists() or not meta_path.exists():
        raise SystemExit("Trained ONNX model not found in models/. Run train_v2.py first.")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onefile",
        "--name",
        "CropGuardAI",
        "--add-data",
        f"{onnx_path};models",
        "--add-data",
        f"{meta_path};models",
        "--collect-binaries",
        "onnxruntime",
        "--hidden-import",
        "onnxruntime",
        "--hidden-import",
        "serial.tools.list_ports",
        "--hidden-import",
        "openpyxl",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "timm",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "sklearn",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "tensorflow",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "PySide6.QtWebEngineCore",
        "--exclude-module",
        "PySide6.QtWebEngineWidgets",
        "--exclude-module",
        "PySide6.QtWebEngineQuick",
        "--exclude-module",
        "PySide6.QtQuick",
        "--exclude-module",
        "PySide6.QtQml",
        "--exclude-module",
        "PySide6.QtPdf",
        "--exclude-module",
        "PySide6.QtPdfWidgets",
        "--exclude-module",
        "PySide6.Qt3DCore",
        "--exclude-module",
        "PySide6.QtMultimedia",
        "--exclude-module",
        "PySide6.QtSql",
        "--exclude-module",
        "PySide6.QtNetwork",
        "--exclude-module",
        "PySide6.QtCharts",
    ]

    # Bundle custom icon & FYP evaluation charts so Metrics tab works 100% standalone!
    if ico_path.exists():
        cmd.extend(["--icon", str(ico_path), "--add-data", f"{ico_path};assets"])
    for png in sorted(MODELS_DIR.glob("*.png")):
        cmd.extend(["--add-data", f"{png};models"])

    cmd.append(str(ROOT / "app.py"))

    print("Building CropGuardAI.exe (v2 Pro with DirectML GPU ONNX + Fused Dual-Backbone)...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    exe_path = ROOT / "dist" / "CropGuardAI.exe"
    print(f"\nSUCCESS: Standalone executable built at {exe_path} ({exe_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
