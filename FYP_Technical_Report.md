# AgriRover (CropGuard AI v2) — FYP Technical Summary & Defense Guide

- **Project Title:** *AgriRover: An Intelligent Autonomous Agricultural Robot for Crop Disease Detection and Precision Spraying*
- **Team Members:** Syed Ali Raza Naqvi (`BENSTONE101`), Samiullah, Syed Shaftain Ali Kazmi
- **Main Supervisor:** Dr. Ali Qureshi
- **Program:** BS Intelligent Systems and Robotics (Session Fall 2023) — Ongoing
- **Department & University:** Department of Information & Communication Engineering, The Islamia University of Bahawalpur

## 1. System Overview
**CropGuard AI** is a real-time precision agriculture system that detects **26 crop-leaf disease/healthy classes** (plus a dedicated **27th `Background / Non-Plant` safety class**) from live cameras, phone screens, uploaded field videos, or batch leaf photos, and automatically selects the exact **Precision Pesticide Spray Channel (`SPRAY 1`–`SPRAY 4` or `NO SPRAY`)** along with variable-rate dosage control.

## 2. Dataset Unification & Leakage Prevention
Three distinct datasets were audited, cleaned, and unified without leakage:
1. **PlantVillage** (`archive/PlantVillage`): Deduplicated by removing the exact nested `PlantVillage/PlantVillage` mirror (**20,638 unique lab leaf images** across 15 Pepper, Potato, and Tomato classes; stratified 85/15 split).
2. **PlantDoc** (`PlantDoc-Dataset-master`): **2,572 real-world field images** across 28 folders aligned to canonical crop-disease keys. Official test split kept strictly held out for unbiased in-the-wild evaluation.
3. **High-Resolution Wild Apple Dataset** (`Test/Test`): **150 DSLR field images** (Apple Healthy, Apple Powdery Mildew, Apple Cedar Rust; 80/20 split).
4. **Non-Leaf Safety Negatives (`Background___No_Leaf`)**: **1,560 train / 280 validation images** combining real-world everyday photography (Imagenette2-160 non-plant classes: rooms, buildings, objects, people, electronics) and synthetic hard negatives (green shirts/walls, office desks, smartphone text screens, skin/face tones).

## 3. Model Architecture & Training Innovations
- **Dual-Backbone Fused Ensemble (`cropguard_model.onnx`, 288×288)**:
  - **Model A**: `ConvNeXt-Tiny` pretrained on **ImageNet-22K** (7×7 depthwise spatial kernels for global leaf/blight structure).
  - **Model B**: `EfficientNetV2-S` pretrained on **ImageNet-21K** (Fused-MBConv blocks for fine-grained lesions & spots).
  - Exported as a **single fused ONNX graph** (35% ConvNeXt-Tiny + 65% EfficientNetV2-S) with an **embedded Class Activation Map (CAM)** output for zero-latency Explainable AI lesion heatmaps.
- **Studio-to-Wild Background Compositing**: 42% of PlantVillage studio leaves are dynamically segmented from flat gray backgrounds and composited onto real-world clutter + simulated smartphone glare during training, closing the lab-to-field domain gap.
- **Regularization & Sampling**: Domain-aware `WeightedRandomSampler` (3.5× boost on real-world wild samples + tempered inverse-frequency class balancing), Mixup (0.35), CutMix (0.35), Label Smoothing (0.08), Model EMA (`decay=0.996`), and FP16 mixed precision on a CUDA GPU.

## 4. Experimental Ablation Results

| Model Architecture | Lab Val Acc (3,101) | Wild Field Disease Acc (266) | Wild Field Spray-Tank Acc (266) | Non-Leaf Rejection (280) |
|---|---|---|---|---|
| **v1 EfficientNet-B2 (IN1K Baseline)** | 99.77% | 74.81% | 89.85% | N/A |
| **v2 ConvNeXt-Tiny (IN22K + BG Comp)** | 99.36% | 79.70% | 92.11% | **100.0%** |
| **v2 EfficientNetV2-S (IN21K + BG Comp)** | 99.48% | 80.08% | **93.23%** | **100.0%** |
| **v2 Dual Ensemble (35/65 Fused ONNX)** | **99.55%** | **81.20%** (+6.39%) | **92.86%** | **100.0%** |

- **Combined Held-Out Accuracy (3,647 images)**: **98.2%** (`Macro F1: 0.93`, `Weighted F1: 0.98`).
- **5-Channel Precision Spray Reliability (Combined)**: **99.18%** (`NO SPRAY` 99.4%, `SPRAY 1` 99.6%, `SPRAY 2` 98.8%, `SPRAY 3` 100.0%, `SPRAY 4` 98.4%).
- **Live Inference Speed (`DmlExecutionProvider` GPU)**: **18.8–35.7 ms/frame (28–53 FPS)** on standard frames with automatic CPU fallback.

## 5. Precision Pesticide Spray Matrix (4 Tanks + Safe Standby)
- **`NO SPRAY` (Channel 0)**: Healthy foliage or Non-Leaf/Background (valves locked OFF).
- **`SPRAY 1` — Broad-Spectrum Fungicide** (*Mancozeb 75% WP / Azoxystrobin*, 2.5 g/L): Blights, Leaf Spots, Scab, Black Rot, Leaf Mold.
- **`SPRAY 2` — Copper Bactericide** (*Copper Hydroxide / Oxychloride*, 2.0 g/L): Bacterial Leaf Spots (agronomically separated from fungicides).
- **`SPRAY 3` — Sulfur / Triazole Fungicide** (*Wettable Sulfur / Myclobutanil*, 2.5 g/L): Powdery Mildew & Rust.
- **`SPRAY 4` — Miticide & Vector Control** (*Abamectin / Neem Oil*, 1.5 mL/L): Spider Mites & Insect-Vectored Viruses (paired with quarantine advisory).
- **Variable-Rate Severity Dosing**: Mild (`<12%` lesion area → `0.7x`), Moderate (`12–32%` → `1.0x`), Severe (`>32%` → `1.3x`).

## 6. Hardware Deployment (Arduino / ESP32)
Flash `arduino_sprayer.ino` onto an Arduino Uno/Nano or ESP32 wired to a 4-channel 5V relay module (pins `D4`–`D7`). Select the COM port in the app (`115200` baud). The firmware includes a **3-second hardware failsafe watchdog** that shuts all nozzles OFF automatically if the USB connection drops.
