# NAQVI AgriRover — CropGuard AI Precision Crop Disease Detection

An end-to-end **computer vision & precision agriculture** system designed for autonomous agricultural rovers (AgriRover). Trained across **PlantVillage**, **PlantDoc** real-world field images, and wild orchard imagery across **26 crop-disease classes + non-leaf background rejection**, mapped directly to **4 precision pesticide spray channels + Safe Standby (`NO SPRAY`)** with Arduino/ESP32 relay control.

**Author:** BENSTONE101 (SYED ALI RAZA NAQVI)

---

## Highlights

- **Dual-Backbone Fused Ensemble (`train_v2.py`)**: Combines `ConvNeXt-Tiny` (IN22K) + `EfficientNetV2-S` (IN21K) (35/65 weighted fusion) exported as a single ONNX graph with an embedded **Class Activation Map (CAM)** lesion heatmap output for zero-latency Explainable AI.
- **Lab-to-Field Domain Generalization**: Studio-to-wild background compositing, domain-aware balanced sampling, Mixup/CutMix, and explicit `Background___No_Leaf` rejection (100% non-leaf rejection in held-out testing).
- **Live Desktop App & Video Analyzer (`app.py`, `engine.py`)**: PySide6 GUI supporting live USB/laptop/Wi-Fi IP cameras, focus-box + confidence gating, temporal smoothing & spray hysteresis, annotated MP4 export, and CSV/HTML spray reports with estimated chemical savings.
- **Hardware Sprayer Firmware (`arduino_sprayer.ino`)**: 4-channel relay controller over USB serial (`115200` baud) with a 3-second hardware failsafe watchdog.

## Evaluation Summary

| Model | Lab Val Acc | Wild Field Acc | Wild Spray-Tank Acc | Non-Leaf Rejection |
|---|---|---|---|---|
| v1 EfficientNet-B2 Baseline | 99.77% | 74.81% | 89.85% | N/A |
| v2 ConvNeXt-Tiny | 99.36% | 79.70% | 92.11% | 100.0% |
| v2 EfficientNetV2-S | 99.48% | 80.08% | 93.23% | 100.0% |
| **v2 Dual Ensemble (Fused ONNX)** | **99.55%** | **81.20%** | **92.86%** | **100.0%** |

See [FYP_Technical_Report.md](FYP_Technical_Report.md) and the evaluation plots inside `models/` for full details.

## Precision Pesticide Spray Matrix

| Channel | Type | Base Dosage | Target Pathogens / Classes |
|---|---|---|---|
| **NO SPRAY** | Standby / Safe | 0 mL/L | Healthy leaves or No Leaf in Frame |
| **SPRAY 1** | Broad-Spectrum Fungicide | 2.5 g/L | Early/Late Blight, Septoria, Target Spot, Leaf Mold, Scab, Black Rot, Corn Blight/Spot |
| **SPRAY 2** | Copper Bactericide | 2.0 g/L | Bell Pepper & Tomato Bacterial Spot |
| **SPRAY 3** | Sulfur / Triazole Fungicide | 2.5 g/L | Powdery Mildew & Rust |
| **SPRAY 4** | Miticide & Vector Control | 1.5 mL/L | Spider Mites, Yellow Leaf Curl Virus, Mosaic Virus |

## Quick Start

> **Note:** Large trained weights (`*.pt`, `cropguard_model.onnx`) and raw datasets are excluded from this repository due to GitHub file-size limits. Train models using `train_v2.py` (or place your exported `cropguard_model.onnx` in `models/`) before running the app.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install PySide6 onnxruntime opencv-python numpy pillow pyserial openpyxl
python app.py
```

For training (`train.py` / `train_v2.py`), also install `torch`, `torchvision`, `timm`, `scikit-learn`, and `matplotlib`.

## License

MIT License — see [LICENSE](LICENSE).
