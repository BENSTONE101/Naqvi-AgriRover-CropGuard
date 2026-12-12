"""CropGuard AI v2 Engine — DirectML/CPU ONNX Inference, Neural No-Leaf Gate, Multi-Zone Field
Boom Scanner, Embedded CAM Lesion Heatmap, Variable-Rate Dosing & Hardware Serial Control.
"""

from __future__ import annotations

import csv
import html
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import onnxruntime as ort

from spray_config import (
    CLASS_INFO,
    CLASS_NAMES,
    SPRAY_CHANNELS,
    DiseaseInfo,
    SprayChannel,
    load_custom_spray_channels,
    save_custom_spray_channels,
    severity_profile,
)

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None


def resolve_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resolve_models_dir() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "models")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "models")
    candidates.append(Path(__file__).resolve().parent / "models")
    for c in candidates:
        if (c / "cropguard_model.onnx").exists():
            return c
    return candidates[-1]


def resolve_assets_dir() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "assets")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets")
    candidates.append(Path(__file__).resolve().parent / "assets")
    for c in candidates:
        if c.exists():
            return c
    return candidates[-1]


@dataclass
class ZoneDetection:
    zone_id: int
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    status: str  # "DETECTED", "NO_LEAF", "UNCERTAIN"
    disease_name: str
    confidence: float
    spray: SprayChannel
    lesion_pct: float


@dataclass
class PredictionResult:
    status: str  # "DETECTED", "NO_LEAF", "UNCERTAIN"
    class_key: str
    disease_info: DiseaseInfo | None
    spray: SprayChannel
    confidence: float  # 0..100
    top3: list[tuple[str, float, int]]  # (display_name, pct, spray_id)
    leaf_coverage_pct: float
    lesion_pct: float
    severity_label: str
    rate_recommendation: str
    dose_multiplier: float
    roi_box: tuple[int, int, int, int]
    leaf_box: tuple[int, int, int, int] | None
    cam_map: np.ndarray | None
    inference_ms: float
    zones: list[ZoneDetection] = field(default_factory=list)


@dataclass
class SprayEvent:
    timestamp_s: float
    frame_idx: int
    disease_name: str
    crop: str
    confidence: float
    severity_label: str
    lesion_pct: float
    spray_id: int
    spray_code: str
    chemical: str
    rate_recommendation: str
    source_file: str = ""


@dataclass
class SessionStats:
    total_frames: int = 0
    leaf_frames: int = 0
    healthy_frames: int = 0
    sprayed_frames: int = 0
    channel_frames: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0, 4: 0})
    events: list[SprayEvent] = field(default_factory=list)
    frame_spray_map: dict[int, int] = field(default_factory=dict)

    @property
    def chemical_saved_pct(self) -> float:
        if self.total_frames == 0:
            return 100.0
        return max(0.0, min(100.0, (1.0 - self.sprayed_frames / self.total_frames) * 100.0))


def softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def analyze_leaf_region(bgr_roi: np.ndarray) -> tuple[float, float, tuple[int, int, int, int] | None]:
    """Sub-millisecond foliage coverage %, lesion severity %, and primary leaf bounding box."""
    orig_h, orig_w = bgr_roi.shape[:2]
    if orig_h == 0 or orig_w == 0:
        return 0.0, 0.0, None

    max_side = max(orig_h, orig_w)
    scale = 320.0 / max_side if max_side > 320 else 1.0
    work = (
        cv2.resize(bgr_roi, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_roi
    )
    h, w = work.shape[:2]

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    healthy_green = (hue >= 32) & (hue <= 95) & (sat >= 35) & (val >= 30)
    lesion_color = (hue >= 8) & (hue < 32) & (sat >= 35) & (val >= 30)
    powdery_pale = (sat < 40) & (val >= 145) & (val <= 245)

    b_f = work[:, :, 0].astype(np.int16)
    g_f = work[:, :, 1].astype(np.int16)
    r_f = work[:, :, 2].astype(np.int16)
    exg = (2 * g_f - r_f - b_f) > 12

    plant_mask = (healthy_green | exg).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    plant_mask = cv2.morphologyEx(plant_mask, cv2.MORPH_CLOSE, kernel)
    plant_mask = cv2.morphologyEx(plant_mask, cv2.MORPH_OPEN, kernel)

    dilated = cv2.dilate(plant_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    leaf_mask = ((plant_mask > 0) | ((dilated > 0) & (lesion_color | powdery_pale))).astype(np.uint8) * 255

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_box: tuple[int, int, int, int] | None = None
    leaf_area = int(np.count_nonzero(leaf_mask))

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > (h * w * 0.015):
            x, y, bw, bh = cv2.boundingRect(largest)
            inv = 1.0 / scale
            leaf_box = (
                int(round(x * inv)),
                int(round(y * inv)),
                min(orig_w, int(round((x + bw) * inv))),
                min(orig_h, int(round((y + bh) * inv))),
            )

    coverage_pct = (leaf_area / float(h * w)) * 100.0
    if leaf_area > 0:
        lesion_pixels = int(np.count_nonzero((leaf_mask > 0) & (lesion_color | powdery_pale)))
        lesion_pct = min(95.0, (lesion_pixels / float(leaf_area)) * 100.0)
    else:
        lesion_pct = 0.0

    return coverage_pct, lesion_pct, leaf_box


class CropGuardEngine:
    """Fast DirectML/CPU ONNX engine with Neural No-Leaf Gate, CAM heatmap, and Multi-Zone Boom Scanner."""

    def __init__(self, models_dir: Path | None = None):
        self.models_dir = models_dir or resolve_models_dir()
        meta_path = self.models_dir / "metadata.json"
        onnx_path = self.models_dir / "cropguard_model.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {onnx_path}. Run train_v2.py first.")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.img_size: int = int(self.meta.get("img_size", 288))
        self.mean = np.array(self.meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(self.meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.class_names: list[str] = self.meta.get("class_names", CLASS_NAMES)
        self.has_bg_class: bool = bool(self.meta.get("has_background_class", "Background___No_Leaf" in self.class_names))

        self.preset_path = resolve_app_dir() / "spray_presets.json"
        self.spray_channels: dict[int, SprayChannel] = load_custom_spray_channels(self.preset_path)

        providers = ort.get_available_providers()
        # Prefer DirectML (GPU on any Windows NVIDIA/AMD/Intel DX12 GPU), then CUDA, then CPU
        preferred = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=preferred or ["CPUExecutionProvider"])
        except Exception:
            self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name

        self._ema_probs: np.ndarray | None = None
        self._pending_spray_id: int = 0
        self._pending_count: int = 0
        self._locked_spray_id: int = 0
        self.stats = SessionStats()

    def reload_presets(self) -> None:
        self.spray_channels = load_custom_spray_channels(self.preset_path)

    def save_presets(self, updated: dict[int, SprayChannel]) -> None:
        self.spray_channels = dict(updated)
        save_custom_spray_channels(self.spray_channels, self.preset_path)

    def reset_session(self) -> None:
        self._ema_probs = None
        self._pending_spray_id = 0
        self._pending_count = 0
        self._locked_spray_id = 0
        self.stats = SessionStats()

    def _preprocess_one(self, bgr_crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return (arr - self.mean) / self.std

    def _preprocess_batch(self, bgr_crops: list[np.ndarray]) -> np.ndarray:
        batch = np.concatenate([self._preprocess_one(c) for c in bgr_crops], axis=0)
        return batch.astype(np.float32)

    def predict_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        conf_threshold: float = 0.55,
        leaf_gate: bool = False,
        min_leaf_pct: float = 5.0,
        use_focus_box: bool = False,
        multizone: bool = False,
        smooth_alpha: float = 0.38,
        dwell_frames: int = 3,
        record_stats: bool = True,
        timestamp_s: float = 0.0,
        frame_idx: int = 0,
        source_file: str = "",
    ) -> PredictionResult:
        if multizone:
            return self._predict_multizone(
                bgr_frame,
                conf_threshold=conf_threshold,
                dwell_frames=dwell_frames,
                record_stats=record_stats,
                timestamp_s=timestamp_s,
                frame_idx=frame_idx,
                source_file=source_file,
            )

        t0 = time.perf_counter()
        fh, fw = bgr_frame.shape[:2]

        if use_focus_box:
            side = int(min(fw, fh) * 0.68)
            x1 = max(0, (fw - side) // 2)
            y1 = max(0, (fh - side) // 2)
            roi_box = (x1, y1, min(fw, x1 + side), min(fh, y1 + side))
        else:
            roi_box = (0, 0, fw, fh)

        rx1, ry1, rx2, ry2 = roi_box
        roi = bgr_frame[ry1:ry2, rx1:rx2]

        leaf_cov_pct, lesion_pct, rel_leaf_box = analyze_leaf_region(roi)
        leaf_box = None
        if rel_leaf_box is not None:
            lx1, ly1, lx2, ly2 = rel_leaf_box
            leaf_box = (rx1 + lx1, ry1 + ly1, rx1 + lx2, ry1 + ly2)

        # Optional secondary HSV leaf gate (neural No_Leaf class is always active!)
        if leaf_gate and not self.has_bg_class and leaf_cov_pct < min_leaf_pct:
            return self._make_no_leaf_result(roi_box, leaf_cov_pct, t0, dwell_frames, record_stats, timestamp_s, frame_idx, source_file)

        infer_crop = roi
        infer_box = roi_box
        if not use_focus_box and leaf_box is not None and leaf_cov_pct >= 5.0:
            lx1, ly1, lx2, ly2 = leaf_box
            bw, bh = lx2 - lx1, ly2 - ly1
            if bw * bh < (fw * fh * 0.52) and bw >= 64 and bh >= 64:
                pad_x, pad_y = int(bw * 0.14), int(bh * 0.14)
                cx1, cy1 = max(0, lx1 - pad_x), max(0, ly1 - pad_y)
                cx2, cy2 = min(fw, lx2 + pad_x), min(fh, ly2 + pad_y)
                infer_crop = bgr_frame[cy1:cy2, cx1:cx2]
                infer_box = (cx1, cy1, cx2, cy2)

        inp = self._preprocess_one(infer_crop)
        logits_out, cam_out = self.session.run(None, {self.input_name: inp})
        probs = softmax_batch(logits_out)[0]

        if smooth_alpha >= 0.99 or self._ema_probs is None:
            smoothed = probs
        else:
            smoothed = smooth_alpha * probs + (1.0 - smooth_alpha) * self._ema_probs
        self._ema_probs = smoothed

        top_indices = np.argsort(smoothed)[::-1][:3]
        top_idx = int(top_indices[0])
        top_conf = float(smoothed[top_idx])
        top_key = self.class_names[top_idx]
        d_info = CLASS_INFO[top_key]

        top3 = [
            (
                CLASS_INFO[self.class_names[int(i)]].display_name,
                float(smoothed[int(i)]) * 100.0,
                CLASS_INFO[self.class_names[int(i)]].spray_id,
            )
            for i in top_indices
        ]

        cam = cam_out[0].astype(np.float32)
        c_max = float(cam.max())
        if c_max > 1e-6:
            cam = cam / c_max

        # 1. Neural Background___No_Leaf rejection (beats desks, rooms, faces, green shirts!)
        if d_info.is_background or (leaf_gate and leaf_cov_pct < min_leaf_pct and d_info.is_healthy):
            res = self._make_no_leaf_result(roi_box, leaf_cov_pct, t0, dwell_frames, record_stats, timestamp_s, frame_idx, source_file, top3=top3)
            return res

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if top_conf < conf_threshold:
            locked = self._update_hysteresis(0, dwell_frames)
            res = PredictionResult(
                status="UNCERTAIN",
                class_key=top_key,
                disease_info=d_info,
                spray=self.spray_channels[locked],
                confidence=top_conf * 100.0,
                top3=top3,
                leaf_coverage_pct=leaf_cov_pct,
                lesion_pct=lesion_pct,
                severity_label="Uncertain",
                rate_recommendation="Hold Leaf Closer / Better Lighting",
                dose_multiplier=0.0,
                roi_box=infer_box,
                leaf_box=leaf_box,
                cam_map=cam,
                inference_ms=elapsed_ms,
            )
        else:
            cam_hot_pct = float((cam > 0.52).mean() * 100.0)
            eff_lesion = 0.0 if d_info.is_healthy else min(95.0, max(lesion_pct, cam_hot_pct * 0.72))
            locked = self._update_hysteresis(d_info.spray_id, dwell_frames)
            sev_label, rate_rec, dose_mult = severity_profile(locked, eff_lesion)

            res = PredictionResult(
                status="DETECTED",
                class_key=top_key,
                disease_info=d_info,
                spray=self.spray_channels[locked],
                confidence=top_conf * 100.0,
                top3=top3,
                leaf_coverage_pct=leaf_cov_pct,
                lesion_pct=eff_lesion,
                severity_label=sev_label,
                rate_recommendation=rate_rec,
                dose_multiplier=dose_mult,
                roi_box=infer_box,
                leaf_box=leaf_box,
                cam_map=cam,
                inference_ms=elapsed_ms,
            )

        if record_stats:
            self._record_stats(res, timestamp_s, frame_idx, source_file)
        return res

    def _predict_multizone(
        self,
        bgr_frame: np.ndarray,
        *,
        conf_threshold: float,
        dwell_frames: int,
        record_stats: bool,
        timestamp_s: float,
        frame_idx: int,
        source_file: str,
    ) -> PredictionResult:
        """3x2 overlapping boom-sprayer grid scanning 6 field zones in ONE batched ONNX call."""
        t0 = time.perf_counter()
        fh, fw = bgr_frame.shape[:2]
        cols, rows = 3, 2
        zw, zh = fw / cols, fh / rows
        crops: list[np.ndarray] = []
        boxes: list[tuple[int, int, int, int]] = []

        for r in range(rows):
            for c in range(cols):
                x1 = max(0, int(c * zw - zw * 0.06))
                y1 = max(0, int(r * zh - zh * 0.06))
                x2 = min(fw, int((c + 1) * zw + zw * 0.06))
                y2 = min(fh, int((r + 1) * zh + zh * 0.06))
                boxes.append((x1, y1, x2, y2))
                crops.append(bgr_frame[y1:y2, x1:x2])

        batch = self._preprocess_batch(crops)
        logits_out, cam_out = self.session.run(None, {self.input_name: batch})
        probs_batch = softmax_batch(logits_out)

        zones: list[ZoneDetection] = []
        best_disease_idx: int | None = None
        best_disease_conf = -1.0
        best_any_idx = 0
        best_any_conf = -1.0

        for zi in range(len(boxes)):
            p = probs_batch[zi]
            idx = int(np.argmax(p))
            conf = float(p[idx])
            key = self.class_names[idx]
            info = CLASS_INFO[key]
            _, les, _ = analyze_leaf_region(crops[zi])

            if info.is_background:
                st = "NO_LEAF"
                sp = self.spray_channels[0]
            elif conf < conf_threshold:
                st = "UNCERTAIN"
                sp = self.spray_channels[0]
            else:
                st = "DETECTED"
                sp = self.spray_channels[info.spray_id]
                if info.spray_id > 0 and conf > best_disease_conf:
                    best_disease_conf = conf
                    best_disease_idx = zi
                if conf > best_any_conf:
                    best_any_conf = conf
                    best_any_idx = zi

            zones.append(
                ZoneDetection(
                    zone_id=zi + 1,
                    box=boxes[zi],
                    status=st,
                    disease_name=info.display_name,
                    confidence=conf * 100.0,
                    spray=sp,
                    lesion_pct=0.0 if info.is_healthy or info.is_background else les,
                )
            )

        winner_zi = best_disease_idx if best_disease_idx is not None else best_any_idx
        win_p = probs_batch[winner_zi]
        top_indices = np.argsort(win_p)[::-1][:3]
        win_cls = int(top_indices[0])
        win_key = self.class_names[win_cls]
        win_info = CLASS_INFO[win_key]
        win_conf = float(win_p[win_cls])
        win_zone = zones[winner_zi]

        top3 = [
            (
                CLASS_INFO[self.class_names[int(i)]].display_name,
                float(win_p[int(i)]) * 100.0,
                CLASS_INFO[self.class_names[int(i)]].spray_id,
            )
            for i in top_indices
        ]

        cam = cam_out[winner_zi].astype(np.float32)
        c_max = float(cam.max())
        if c_max > 1e-6:
            cam = cam / c_max

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target_sid = win_zone.spray.spray_id if win_zone.status == "DETECTED" else 0
        locked = self._update_hysteresis(target_sid, max(1, dwell_frames - 1))
        sev_label, rate_rec, dose_mult = severity_profile(locked, win_zone.lesion_pct)

        status = win_zone.status
        if all(z.status == "NO_LEAF" for z in zones):
            status = "NO_LEAF"

        res = PredictionResult(
            status=status,
            class_key=win_key,
            disease_info=None if status == "NO_LEAF" else win_info,
            spray=self.spray_channels[locked],
            confidence=win_conf * 100.0,
            top3=top3,
            leaf_coverage_pct=100.0 if status != "NO_LEAF" else 0.0,
            lesion_pct=win_zone.lesion_pct,
            severity_label=sev_label if status == "DETECTED" else ("No Target" if status == "NO_LEAF" else "Uncertain"),
            rate_recommendation=rate_rec if status == "DETECTED" else "Multi-Zone Standby",
            dose_multiplier=dose_mult,
            roi_box=win_zone.box,
            leaf_box=None,
            cam_map=cam,
            inference_ms=elapsed_ms,
            zones=zones,
        )
        if record_stats:
            self._record_stats(res, timestamp_s, frame_idx, source_file)
        return res

    def _make_no_leaf_result(
        self,
        roi_box: tuple[int, int, int, int],
        leaf_cov_pct: float,
        t0: float,
        dwell_frames: int,
        record_stats: bool,
        timestamp_s: float,
        frame_idx: int,
        source_file: str,
        top3: list[tuple[str, float, int]] | None = None,
    ) -> PredictionResult:
        if self._ema_probs is not None:
            self._ema_probs *= 0.45
        self._locked_spray_id = self._update_hysteresis(0, dwell_frames)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = PredictionResult(
            status="NO_LEAF",
            class_key="Background___No_Leaf",
            disease_info=CLASS_INFO["Background___No_Leaf"],
            spray=self.spray_channels[0],
            confidence=0.0,
            top3=top3 or [],
            leaf_coverage_pct=leaf_cov_pct,
            lesion_pct=0.0,
            severity_label="No Target",
            rate_recommendation="Standby — No Leaf Detected",
            dose_multiplier=0.0,
            roi_box=roi_box,
            leaf_box=None,
            cam_map=None,
            inference_ms=elapsed_ms,
        )
        if record_stats:
            self._record_stats(res, timestamp_s, frame_idx, source_file)
        return res

    def _update_hysteresis(self, candidate_spray_id: int, dwell_frames: int) -> int:
        if dwell_frames <= 1:
            self._locked_spray_id = candidate_spray_id
            return candidate_spray_id
        if candidate_spray_id == self._pending_spray_id:
            self._pending_count += 1
        else:
            self._pending_spray_id = candidate_spray_id
            self._pending_count = 1
        if self._pending_count >= dwell_frames:
            self._locked_spray_id = candidate_spray_id
        return self._locked_spray_id

    def _record_stats(self, res: PredictionResult, timestamp_s: float, frame_idx: int, source_file: str = "") -> None:
        self.stats.total_frames += 1
        sid = res.spray.spray_id
        self.stats.channel_frames[sid] = self.stats.channel_frames.get(sid, 0) + 1
        self.stats.frame_spray_map[frame_idx] = sid
        if res.status == "DETECTED" and res.disease_info is not None and not res.disease_info.is_background:
            self.stats.leaf_frames += 1
            if sid == 0:
                self.stats.healthy_frames += 1
            else:
                self.stats.sprayed_frames += 1
                last_ev = self.stats.events[-1] if self.stats.events else None
                should_log = (
                    bool(source_file)
                    or last_ev is None
                    or last_ev.spray_id != sid
                    or last_ev.disease_name != res.disease_info.display_name
                    or (timestamp_s - last_ev.timestamp_s) >= 2.0
                )
                if should_log:
                    self.stats.events.append(
                        SprayEvent(
                            timestamp_s=round(timestamp_s, 2),
                            frame_idx=frame_idx,
                            disease_name=res.disease_info.display_name,
                            crop=res.disease_info.crop,
                            confidence=round(res.confidence, 1),
                            severity_label=res.severity_label,
                            lesion_pct=round(res.lesion_pct, 1),
                            spray_id=sid,
                            spray_code=res.spray.code,
                            chemical=res.spray.chemical,
                            rate_recommendation=res.rate_recommendation,
                            source_file=source_file,
                        )
                    )


def draw_hud(
    bgr_frame: np.ndarray,
    result: PredictionResult,
    *,
    show_heatmap: bool = True,
    show_focus_box: bool = False,
) -> np.ndarray:
    """Render CAM lesion heatmap, Multi-Zone boom grid OR leaf box, and scaled precision HUD."""
    canvas = bgr_frame.copy()
    fh, fw = canvas.shape[:2]
    x1, y1, x2, y2 = result.roi_box
    color = result.spray.bgr
    s = max(0.55, fw / 960.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Explainable AI Lesion Heatmap (CAM)
    if (
        show_heatmap
        and result.cam_map is not None
        and result.status == "DETECTED"
        and result.spray.spray_id > 0
        and (x2 - x1) > 8
        and (y2 - y1) > 8
    ):
        cam_resized = cv2.resize(result.cam_map, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
        cam_uint8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_TURBO)
        mask = np.clip((cam_resized - 0.34) / 0.66, 0.0, 1.0) * 0.55
        mask3 = mask[:, :, None]
        roi_slice = canvas[y1:y2, x1:x2].astype(np.float32)
        blended = roi_slice * (1.0 - mask3) + heat.astype(np.float32) * mask3
        canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    # 2. Multi-Zone Field Boom Overlay (if active)
    if result.zones:
        bar_h_est = int(round(78 * s))
        for z in result.zones:
            zx1, zy1, zx2, zy2 = z.box
            zc = z.spray.bgr if z.status == "DETECTED" else (110, 120, 135)
            thick = max(2, int(round((3.0 if z.spray.spray_id > 0 else 1.4) * s)))
            cv2.rectangle(canvas, (zx1 + 2, max(bar_h_est + 2, zy1 + 2)), (zx2 - 2, zy2 - 2), zc, thick, cv2.LINE_AA)
            z_lbl = f"Z{z.zone_id}: {z.spray.code}" if z.status == "DETECTED" else f"Z{z.zone_id}: Empty"
            if z.status == "DETECTED" and z.spray.spray_id > 0:
                short_d = z.disease_name.split("—")[-1].strip()[:18]
                z_lbl = f"Z{z.zone_id}: {short_d} ({z.spray.code})"
            z_lbl = z_lbl.replace("—", "-")
            ly = max(bar_h_est + int(24 * s), zy1 + int(24 * s))
            cv2.rectangle(canvas, (zx1 + 4, ly - int(18 * s)), (min(zx2 - 4, zx1 + int(235 * s)), ly + int(6 * s)), (15, 20, 28), -1)
            cv2.putText(canvas, z_lbl, (zx1 + 8, ly), font, 0.44 * s, zc, max(1, int(round(1.3 * s))), cv2.LINE_AA)
    else:
        # 2b. Focus Guide Box (for webcam / phone screen demo)
        if show_focus_box:
            corner = max(18, min(x2 - x1, y2 - y1) // 8)
            thick = max(2, int(round(3 * s)))
            for (px, py), (dx, dy) in [
                ((x1, y1), (1, 1)),
                ((x2, y1), (-1, 1)),
                ((x1, y2), (1, -1)),
                ((x2, y2), (-1, -1)),
            ]:
                cv2.line(canvas, (px, py), (px + dx * corner, py), color, thick, cv2.LINE_AA)
                cv2.line(canvas, (px, py), (px, py + dy * corner), color, thick, cv2.LINE_AA)

        # 3. Detected Leaf Bounding Box
        if result.leaf_box is not None and result.status != "NO_LEAF":
            lx1, ly1, lx2, ly2 = result.leaf_box
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, max(2, int(round(2 * s))), cv2.LINE_AA)

    # 4. Proportionally Scaled Translucent Top HUD Bar
    bar_h = int(round(78 * s))
    thick_line = max(2, int(round(3 * s)))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (fw, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
    cv2.line(canvas, (0, bar_h), (fw, bar_h), color, thick_line)

    pad = int(round(14 * s))
    pill_w = int(round(215 * s))
    px1 = max(pad, fw - pill_w - pad)
    py1 = int(round(11 * s))
    px2 = fw - pad
    py2 = bar_h - int(round(11 * s))
    cv2.rectangle(canvas, (px1, py1), (px2, py2), color, -1)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), (255, 255, 255), max(1, int(round(1.5 * s))), cv2.LINE_AA)

    badge_text = result.spray.code
    scale_b = 0.78 * s
    t_b = max(1, int(round(2.2 * s)))
    (tw, th), _ = cv2.getTextSize(badge_text, font, scale_b, t_b)
    tx = px1 + max(4, (px2 - px1 - tw) // 2)
    ty = py1 + (py2 - py1 + th) // 2
    cv2.putText(canvas, badge_text, (tx, ty), font, scale_b, (255, 255, 255), t_b, cv2.LINE_AA)

    scale_main = 0.72 * s
    scale_sub = 0.47 * s
    t_main = max(1, int(round(2.0 * s)))
    t_sub = max(1, int(round(1.2 * s)))
    if result.status == "NO_LEAF":
        main_txt = "SCANNING - No Leaf Detected (Background / Object)"
        sub_txt = "Hold leaf or phone screen in frame  |  All Spray Valves LOCKED OFF"
    elif result.status == "UNCERTAIN":
        main_txt = f"UNCERTAIN ({result.confidence:.0f}%) - Move Closer"
        sub_txt = f"Top guess: {result.disease_info.display_name if result.disease_info else 'N/A'}  |  Spray Standby"
    else:
        mode_tag = "[BOOM 3x2] " if result.zones else ""
        main_txt = f"{mode_tag}{result.disease_info.display_name}  ({result.confidence:.1f}%)"
        sub_txt = (
            f"{result.spray.title}  |  Severity: {result.severity_label} ({result.lesion_pct:.0f}%)  |  "
            f"{result.rate_recommendation}"
        )

    main_txt = main_txt.replace("—", "-")
    sub_txt = sub_txt.replace("—", "-")
    cv2.putText(canvas, main_txt, (pad, int(bar_h * 0.44)), font, scale_main, (245, 248, 252), t_main, cv2.LINE_AA)
    cv2.putText(canvas, sub_txt, (pad, int(bar_h * 0.80)), font, scale_sub, (185, 200, 215), t_sub, cv2.LINE_AA)
    return canvas


def export_annotated_video(
    engine: CropGuardEngine,
    input_path: Path,
    output_path: Path,
    *,
    conf_threshold: float = 0.55,
    leaf_gate: bool = False,
    show_heatmap: bool = True,
    multizone: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
) -> SessionStats:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    engine.reset_session()

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = idx / fps
            res = engine.predict_frame(
                frame,
                conf_threshold=conf_threshold,
                leaf_gate=leaf_gate,
                use_focus_box=False,
                multizone=multizone,
                smooth_alpha=0.38,
                dwell_frames=3,
                record_stats=True,
                timestamp_s=ts,
                frame_idx=idx,
            )
            annotated = draw_hud(frame, res, show_heatmap=show_heatmap, show_focus_box=False)
            writer.write(annotated)
            idx += 1
            if progress_cb and (idx % 3 == 0 or idx >= total):
                progress_cb(idx, total)
    finally:
        cap.release()
        writer.release()

    return engine.stats


def inspect_image_folder(
    engine: CropGuardEngine,
    folder_path: Path,
    *,
    conf_threshold: float = 0.55,
    progress_cb: Callable[[int, int], None] | None = None,
) -> SessionStats:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted(p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in exts)
    engine.reset_session()
    total = max(1, len(imgs))
    for i, p in enumerate(imgs):
        data = np.fromfile(str(p), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is not None:
            engine.predict_frame(
                bgr,
                conf_threshold=conf_threshold,
                leaf_gate=False,
                use_focus_box=False,
                smooth_alpha=1.0,
                dwell_frames=1,
                record_stats=True,
                timestamp_s=float(i),
                frame_idx=i,
                source_file=p.name,
            )
        if progress_cb:
            progress_cb(i + 1, total)
    return engine.stats


def export_session_csv(stats: SessionStats, out_path: Path) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Timestamp (s)", "Frame / File", "Crop", "Disease", "Confidence (%)",
            "Severity", "Lesion Area (%)", "Spray Channel", "Chemical", "Rate Recommendation",
        ])
        for ev in stats.events:
            ref = ev.source_file or str(ev.frame_idx)
            w.writerow([
                f"{ev.timestamp_s:.2f}", ref, ev.crop, ev.disease_name,
                f"{ev.confidence:.1f}", ev.severity_label, f"{ev.lesion_pct:.1f}",
                ev.spray_code, ev.chemical, ev.rate_recommendation,
            ])


def export_session_excel(
    stats: SessionStats,
    out_path: Path,
    *,
    source_name: str = "Inspection Session",
    channels: dict[int, SprayChannel] | None = None,
) -> None:
    """Export a formatted multi-sheet Excel (.xlsx) report with Summary, Timeline, and Spray Matrix."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    ch_map = channels or SPRAY_CHANNELS
    wb = Workbook()

    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    sub_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    hdr_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Segoe UI", size=15, bold=True, color="0284C7")
    bold_font = Font(name="Segoe UI", size=10, bold=True, color="0F172A")
    body_font = Font(name="Segoe UI", size=10, color="1E293B")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    def _auto_fit(ws) -> None:
        for col in ws.columns:
            max_len = 10
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                val = str(cell.value or "")
                if len(val) > max_len:
                    max_len = len(val)
            ws.column_dimensions[col_letter].width = min(48, max_len + 4)

    # --- Sheet 1: Summary & Analytics ---
    ws_sum = wb.active
    ws_sum.title = "Summary & Analytics"
    ws_sum["A1"] = "CropGuard AI v2 — Precision Pesticide Spray Report"
    ws_sum["A1"].font = title_font
    ws_sum["A2"] = f"Source: {source_name}"
    ws_sum["A3"] = f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}"
    ws_sum["A2"].font = body_font
    ws_sum["A3"].font = body_font

    kpi_rows = [
        ("Metric", "Value"),
        ("Total Frames / Images Analyzed", stats.total_frames),
        ("Healthy Foliage Detections", stats.healthy_frames),
        ("Diseased (Sprayed) Detections", stats.sprayed_frames),
        ("Logged Spray Events", len(stats.events)),
        ("Estimated Pesticide Saved (%)", round(stats.chemical_saved_pct, 2)),
    ]
    start_r = 5
    for idx_r, (k, v) in enumerate(kpi_rows, start=start_r):
        c1, c2 = ws_sum.cell(row=idx_r, column=1, value=k), ws_sum.cell(row=idx_r, column=2, value=v)
        if idx_r == start_r:
            c1.fill = hdr_fill
            c2.fill = hdr_fill
            c1.font = hdr_font
            c2.font = hdr_font
        else:
            c1.font = bold_font
            c2.font = body_font
        c1.border = thin_border
        c2.border = thin_border

    ch_start = start_r + len(kpi_rows) + 2
    ch_headers = ["Spray Channel", "Category", "Chemical", "Frames Triggered", "Share (%)"]
    for c_i, h_txt in enumerate(ch_headers, start=1):
        cell = ws_sum.cell(row=ch_start, column=c_i, value=h_txt)
        cell.fill = sub_fill
        cell.font = hdr_font
        cell.border = thin_border

    tot_f = max(1, stats.total_frames)
    for offset, sid in enumerate((0, 1, 2, 3, 4), start=1):
        ch = ch_map[sid]
        cnt = stats.channel_frames.get(sid, 0)
        pct = round(cnt / tot_f * 100.0, 2)
        vals = [ch.code, ch.title, ch.chemical, cnt, pct]
        for c_i, val in enumerate(vals, start=1):
            cell = ws_sum.cell(row=ch_start + offset, column=c_i, value=val)
            cell.border = thin_border
            if c_i == 1:
                hex_rgb = ch.color_hex.lstrip("#")
                cell.fill = PatternFill(start_color=hex_rgb, end_color=hex_rgb, fill_type="solid")
                cell.font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="center")
            else:
                cell.font = body_font
    _auto_fit(ws_sum)

    # --- Sheet 2: Spray Event Timeline ---
    ws_ev = wb.create_sheet("Spray Event Timeline")
    ev_headers = [
        "Timestamp (s)", "Frame / File", "Crop", "Disease", "Confidence (%)",
        "Severity", "Lesion Area (%)", "Spray Channel", "Chemical", "Rate Recommendation",
    ]
    for c_i, h_txt in enumerate(ev_headers, start=1):
        cell = ws_ev.cell(row=1, column=c_i, value=h_txt)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = thin_border
        cell.alignment = Alignment(horizontal="center")

    for r_i, ev in enumerate(stats.events, start=2):
        ref = ev.source_file or ev.frame_idx
        row_vals = [
            round(ev.timestamp_s, 2), ref, ev.crop, ev.disease_name,
            round(ev.confidence, 1), ev.severity_label, round(ev.lesion_pct, 1),
            ev.spray_code, ev.chemical, ev.rate_recommendation,
        ]
        ch = ch_map.get(ev.spray_id, ch_map[0])
        for c_i, val in enumerate(row_vals, start=1):
            cell = ws_ev.cell(row=r_i, column=c_i, value=val)
            cell.border = thin_border
            if c_i == 8:
                hex_rgb = ch.color_hex.lstrip("#")
                cell.fill = PatternFill(start_color=hex_rgb, end_color=hex_rgb, fill_type="solid")
                cell.font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="center")
            else:
                cell.font = body_font

    ws_ev.freeze_panes = "A2"
    ws_ev.auto_filter.ref = f"A1:J{max(1, len(stats.events) + 1)}"
    _auto_fit(ws_ev)

    # --- Sheet 3: Spray Tank Matrix ---
    ws_mtx = wb.create_sheet("Spray Tank Matrix")
    mtx_headers = ["Channel ID", "Code", "Tank Title", "Chemical", "Active Ingredient", "Base Dosage", "Target Pathogens"]
    for c_i, h_txt in enumerate(mtx_headers, start=1):
        cell = ws_mtx.cell(row=1, column=c_i, value=h_txt)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = thin_border
    for r_i, sid in enumerate((0, 1, 2, 3, 4), start=2):
        ch = ch_map[sid]
        vals = [ch.spray_id, ch.code, ch.title, ch.chemical, ch.active_ingredient, ch.base_dosage, ch.target_group]
        for c_i, val in enumerate(vals, start=1):
            cell = ws_mtx.cell(row=r_i, column=c_i, value=val)
            cell.border = thin_border
            cell.font = bold_font if c_i <= 2 else body_font
    _auto_fit(ws_mtx)

    wb.save(str(out_path))


def export_session_html(stats: SessionStats, out_path: Path, source_name: str = "Inspection Session") -> None:
    rows_html = []
    for ev in stats.events:
        ch = SPRAY_CHANNELS[ev.spray_id]
        time_col = html.escape(ev.source_file) if ev.source_file else f"{ev.timestamp_s:.2f}s"
        rows_html.append(
            f"<tr><td>{time_col}</td><td>{html.escape(ev.disease_name)}</td>"
            f"<td>{ev.confidence:.1f}%</td><td>{html.escape(ev.severity_label)} ({ev.lesion_pct:.0f}%)</td>"
            f"<td><span class='badge' style='background:{ch.color_hex}'>{html.escape(ev.spray_code)}</span></td>"
            f"<td>{html.escape(ev.chemical)}</td><td>{html.escape(ev.rate_recommendation)}</td></tr>"
        )
    table_body = "\n".join(rows_html) or "<tr><td colspan='7'>No spray events triggered (all foliage healthy).</td></tr>"
    ch_bars = []
    tot = max(1, stats.total_frames)
    for sid in range(5):
        ch = SPRAY_CHANNELS[sid]
        pct = stats.channel_frames.get(sid, 0) / tot * 100.0
        ch_bars.append(
            f"<div class='bar-row'><span>{html.escape(ch.code)} ({pct:.1f}%)</span>"
            f"<div class='bar-bg'><div class='bar-fg' style='width:{pct:.1f}%;background:{ch.color_hex}'></div></div></div>"
        )
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>CropGuard AI — Precision Spray Report</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; background:#0f172a; color:#e2e8f0; margin:32px; }}
h1 {{ color:#38bdf8; margin-bottom:4px; }}
.meta {{ color:#94a3b8; margin-bottom:20px; }}
.cards {{ display:flex; gap:16px; margin-bottom:20px; flex-wrap:wrap; }}
.card {{ background:#1e293b; padding:16px 22px; border-radius:10px; min-width:155px; border:1px solid #334155; }}
.val {{ font-size:26px; font-weight:700; color:#f8fafc; }}
.lbl {{ font-size:12px; color:#94a3b8; text-transform:uppercase; }}
.bars {{ background:#1e293b; padding:16px 20px; border-radius:10px; border:1px solid #334155; margin-bottom:22px; }}
.bar-row {{ margin-bottom:8px; font-size:13px; }}
.bar-bg {{ background:#0f172a; height:10px; border-radius:5px; overflow:hidden; margin-top:3px; }}
.bar-fg {{ height:100%; border-radius:5px; }}
table {{ width:100%; border-collapse:collapse; background:#1e293b; border-radius:10px; overflow:hidden; }}
th, td {{ padding:10px 14px; text-align:left; border-bottom:1px solid #334155; font-size:13px; }}
th {{ background:#0b1220; color:#cbd5e1; }}
.badge {{ padding:3px 9px; border-radius:99px; color:#fff; font-weight:700; font-size:12px; }}
</style></head><body>
<h1>CropGuard AI v2 — Precision Pesticide Spray Report</h1>
<div class="meta">Source: {html.escape(source_name)} | Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class="cards">
  <div class="card"><div class="lbl">Frames / Images</div><div class="val">{stats.total_frames}</div></div>
  <div class="card"><div class="lbl">Healthy Targets</div><div class="val">{stats.healthy_frames}</div></div>
  <div class="card"><div class="lbl">Sprayed Targets</div><div class="val">{stats.sprayed_frames}</div></div>
  <div class="card"><div class="lbl">Chemical Saved</div><div class="val" style="color:#10b981">{stats.chemical_saved_pct:.1f}%</div></div>
  <div class="card"><div class="lbl">Spray Events</div><div class="val">{len(stats.events)}</div></div>
</div>
<div class="bars">{"".join(ch_bars)}</div>
<table><thead><tr>
  <th>Time / File</th><th>Diagnosis</th><th>Conf.</th><th>Severity</th><th>Channel</th><th>Pesticide</th><th>Rate</th>
</tr></thead><tbody>{table_body}</tbody></table>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


class SerialSprayer:
    """Optional USB Serial controller for Arduino/ESP32 4-relay precision spray hardware."""

    def __init__(self):
        self._ser = None
        self._last_sent_ch: int | None = None
        self._last_send_time: float = 0.0

    @staticmethod
    def list_ports() -> list[str]:
        if serial is None:
            return []
        return [p.device for p in serial.tools.list_ports.comports()]

    @property
    def connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def connect(self, port: str, baud: int = 115200) -> None:
        if serial is None:
            raise RuntimeError("pyserial is not installed.")
        self.disconnect()
        self._ser = serial.Serial(port, baudrate=baud, timeout=0.2)
        self._last_sent_ch = None
        self._last_send_time = 0.0

    def disconnect(self) -> None:
        if self._ser is not None:
            try:
                self._ser.write(b"SPRAY:0\n")
                self._ser.close()
            except Exception:
                pass
            self._ser = None
            self._last_sent_ch = None

    def send_channel(self, spray_id: int, force: bool = False) -> None:
        if not self.connected:
            return
        now = time.monotonic()
        if force or spray_id != self._last_sent_ch or (now - self._last_send_time) > 1.2:
            cmd = SPRAY_CHANNELS.get(spray_id, SPRAY_CHANNELS[0]).serial_cmd.encode("ascii")
            try:
                self._ser.write(cmd)
                self._last_sent_ch = spray_id
                self._last_send_time = now
            except Exception:
                self.disconnect()
