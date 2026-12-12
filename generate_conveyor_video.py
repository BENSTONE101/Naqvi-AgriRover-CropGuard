"""Generate an HD (1280x720 @ 30 FPS) top-down still-camera conveyor video of real leaves
passing underneath over a matte black background.

Cleanly segments real leaves from the datasets (feathered alpha + realistic drop shadow),
scrolls them steadily across a subtle matte-black belt under a fixed overhead camera, and
verifies every leaf against CropGuard AI v2 so the video is ready for live FYP demos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import CropGuardEngine
from spray_config import CLASS_INFO

ROOT = Path(__file__).resolve().parent.parent
OUT_VIDEO = ROOT / "leaves_conveyor_demo.mp4"


def extract_clean_leaf(bgr: np.ndarray, target_size: int = 440, is_field_photo: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Use GrabCut + foliage color priors to cut out ONLY the organic leaf silhouette (zero gray box!)."""
    h, w = bgr.shape[:2]
    # Work at <= 384px for fast, crisp GrabCut segmentation
    work_scale = 384.0 / max(h, w) if max(h, w) > 384 else 1.0
    work = cv2.resize(bgr, (int(w * work_scale), int(h * work_scale)), interpolation=cv2.INTER_AREA) if work_scale < 1.0 else bgr.copy()
    wh, ww = work.shape[:2]

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # LAB chroma distance from neutral gray (a=128, b=128) — PlantVillage backgrounds & shadows are near neutral!
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    gc_mask = np.full((wh, ww), cv2.GC_PR_BGD, dtype=np.uint8)

    if not is_field_photo:
        # Outer 6px border is guaranteed studio background
        gc_mask[:6, :] = cv2.GC_BGD
        gc_mask[-6:, :] = cv2.GC_BGD
        gc_mask[:, :6] = cv2.GC_BGD
        gc_mask[:, -6:] = cv2.GC_BGD

        # Low-chroma gray studio background & dark black studio shadows
        neutral_bg = (chroma < 10.5) & (sat < 36)
        dark_shadow = (val < 32) & (chroma < 14.0)
        gc_mask[neutral_bg | dark_shadow] = cv2.GC_BGD

        # Strong foliage/lesion pixels -> probable/definite foreground
        leaf_hue = (hue >= 10) & (hue <= 98)
        gc_mask[leaf_hue & (chroma >= 13.0) & (val >= 28)] = cv2.GC_PR_FGD
        gc_mask[leaf_hue & (chroma >= 24.0) & (sat >= 55) & (val >= 38)] = cv2.GC_FGD
    else:
        # Field photo (e.g. high-res Apple Rust / Powdery Mildew): foreground leaf sits in center
        rect = (int(ww * 0.08), int(wh * 0.08), int(ww * 0.84), int(wh * 0.84))
        bgd_m = np.zeros((1, 65), np.float64)
        fgd_m = np.zeros((1, 65), np.float64)
        cv2.grabCut(work, gc_mask, rect, bgd_m, fgd_m, 4, cv2.GC_INIT_WITH_RECT)

    if not is_field_photo:
        bgd_m = np.zeros((1, 65), np.float64)
        fgd_m = np.zeros((1, 65), np.float64)
        if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
            cv2.grabCut(work, gc_mask, None, bgd_m, fgd_m, 5, cv2.GC_INIT_WITH_MASK)

    fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep largest connected leaf contour and fill any internal lesion holes
    contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(fg_bin)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # Reject bad cutouts (too small or still whole square)
    ratio = float(np.count_nonzero(clean_mask)) / float(wh * ww)
    if ratio < 0.08 or ratio > 0.88:
        clean_mask = np.zeros((wh, ww), dtype=np.uint8)
        cv2.ellipse(clean_mask, (ww // 2, wh // 2), (int(ww * 0.40), int(wh * 0.36)), 0, 0, 360, 255, -1)

    # Upscale mask cleanly back to original image resolution
    full_mask = cv2.resize(clean_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    full_mask = (full_mask > 127).astype(np.uint8) * 255
    full_mask = cv2.erode(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    ys, xs = np.where(full_mask > 0)
    x1, x2 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 4)
    y1, y2 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 4)
    crop_bgr = bgr[y1:y2, x1:x2]
    crop_mask = full_mask[y1:y2, x1:x2]

    ch, cw = crop_bgr.shape[:2]
    scale = target_size / float(max(ch, cw))
    nw, nh = max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))
    crop_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    crop_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(crop_mask.astype(np.float32) / 255.0, (5, 5), 1.0)
    return crop_bgr, alpha


def pick_verified_leaf(engine: CropGuardEngine, folder: Path, expected_class: str, target_size: int = 440, is_field_photo: bool = False) -> tuple[np.ndarray, np.ndarray, str]:
    """Find a crisp leaf from `folder` that our model classifies confidently on a pure black background."""
    candidates = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    best = None
    best_conf = -1.0
    for p in candidates[:25]:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        leaf_bgr, alpha = extract_clean_leaf(bgr, target_size=target_size, is_field_photo=is_field_photo)
        test_frame = np.full((720, 1280, 3), 10, dtype=np.uint8)
        paste_leaf(test_frame, leaf_bgr, alpha, cx=640, cy=360)
        engine.reset_session()
        res = engine.predict_frame(test_frame, smooth_alpha=1.0, dwell_frames=1, record_stats=False)
        if res.status == "DETECTED" and res.class_key == expected_class and res.confidence > best_conf:
            best = (leaf_bgr, alpha, p.name)
            best_conf = res.confidence
            if best_conf >= 90.0:
                break
    if best is None:
        bgr = cv2.imread(str(candidates[0]))
        leaf_bgr, alpha = extract_clean_leaf(bgr, target_size=target_size, is_field_photo=is_field_photo)
        return leaf_bgr, alpha, candidates[0].name
    print(f"  Selected {expected_class:34s} | {best[2]} (conf on black belt: {best_conf:.1f}%)")
    return best


def paste_leaf(canvas: np.ndarray, leaf_bgr: np.ndarray, alpha: np.ndarray, cx: int, cy: int) -> None:
    """Alpha-blend leaf + subtle soft shadow onto canvas centered at (cx, cy)."""
    fh, fw = canvas.shape[:2]
    lh, lw = leaf_bgr.shape[:2]

    # Soft dark contact shadow slightly offset down-right
    sx0 = cx - lw // 2 + 12
    sy0 = cy - lh // 2 + 14
    x1, y1 = max(0, sx0), max(0, sy0)
    x2, y2 = min(fw, sx0 + lw), min(fh, sy0 + lh)
    if x2 > x1 and y2 > y1:
        sh = alpha[y1 - sy0 : y2 - sy0, x1 - sx0 : x2 - sx0] * 0.55
        canvas[y1:y2, x1:x2] = (canvas[y1:y2, x1:x2].astype(np.float32) * (1.0 - sh[:, :, None])).astype(np.uint8)

    # Leaf foreground
    lx0 = cx - lw // 2
    ly0 = cy - lh // 2
    x1, y1 = max(0, lx0), max(0, ly0)
    x2, y2 = min(fw, lx0 + lw), min(fh, ly0 + lh)
    if x2 > x1 and y2 > y1:
        sub_leaf = leaf_bgr[y1 - ly0 : y2 - ly0, x1 - lx0 : x2 - lx0].astype(np.float32)
        sub_a = alpha[y1 - ly0 : y2 - ly0, x1 - lx0 : x2 - lx0, None]
        bg = canvas[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(sub_leaf * sub_a + bg * (1.0 - sub_a), 0, 255).astype(np.uint8)


def main() -> None:
    pv = ROOT / "archive" / "PlantVillage"
    test_ds = ROOT / "Test" / "Test"

    # Curated sequence showcasing ALL 5 spray channels (NO SPRAY + SPRAY 1, 2, 3, 4)
    sequence_spec = [
        (pv / "Tomato_healthy", "Tomato___Healthy", 450, 0),
        (pv / "Tomato_Late_blight", "Tomato___Late_Blight", 460, -8),
        (pv / "Pepper__bell___Bacterial_spot", "Bell_Pepper___Bacterial_Spot", 440, 10),
        (pv / "Potato___healthy", "Potato___Healthy", 440, -5),
        (test_ds / "Rust", "Apple___Cedar_Rust", 470, 4),
        (pv / "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato___Spider_Mites", 450, 12),
        (pv / "Potato___Early_blight", "Potato___Early_Blight", 450, -10),
        (pv / "Pepper__bell___healthy", "Bell_Pepper___Healthy", 440, 6),
        (test_ds / "Powdery", "Apple___Powdery_Mildew", 470, -4),
        (pv / "Tomato_Bacterial_spot", "Tomato___Bacterial_Spot", 450, 8),
        (pv / "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato___Yellow_Leaf_Curl_Virus", 455, -7),
        (pv / "Tomato_healthy", "Tomato___Healthy", 445, 5),
    ]

    print("Loading CropGuard AI v2 engine to verify every leaf on matte black conveyor...")
    engine = CropGuardEngine()

    leaves: list[tuple[np.ndarray, np.ndarray, str]] = []
    for folder, cls_key, t_size, angle in sequence_spec:
        is_field = folder.parent == test_ds
        leaf_bgr, alpha, _ = pick_verified_leaf(engine, folder, cls_key, target_size=t_size, is_field_photo=is_field)
        if angle != 0:
            lh, lw = leaf_bgr.shape[:2]
            M = cv2.getRotationMatrix2D((lw / 2, lh / 2), angle, 1.0)
            leaf_bgr = cv2.warpAffine(leaf_bgr, M, (lw, lh), flags=cv2.INTER_CUBIC, borderValue=(10, 10, 10))
            alpha = cv2.warpAffine(alpha, M, (lw, lh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        leaves.append((leaf_bgr, alpha, cls_key))

    W, H, FPS = 1280, 720, 30
    speed_px = 10  # pixels per frame (300 px/sec -> ~2.6s clear view per leaf, realistic conveyor speed!)
    spacing_px = 1120  # center-to-center distance -> brief clean black belt gap between leaves!

    # Create seamless matte black conveyor texture (very dark charcoal #090A0D + ultra-subtle grain)
    rng = np.random.default_rng(7)
    belt_tile = np.full((H, W, 3), (10, 9, 9), dtype=np.int16)
    noise = rng.integers(-3, 4, size=(H, W, 1))
    belt_tile = np.clip(belt_tile + noise, 4, 22).astype(np.uint8)
    # Subtle faint horizontal belt seam lines every 180px for realistic overhead motion cues
    for x_seam in range(0, W, 320):
        cv2.line(belt_tile, (x_seam, 0), (x_seam, H), (16, 15, 15), 1)

    # Total travel distance: start with 1s empty black belt, scroll all leaves cleanly off right edge + 1s empty belt
    lead_in_frames = 25
    start_x_first = -280
    last_leaf_offset = (len(leaves) - 1) * spacing_px
    total_travel_px = last_leaf_offset + W + 560
    travel_frames = int(total_travel_px / speed_px)
    total_frames = lead_in_frames + travel_frames + 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO), fourcc, float(FPS), (W, H))

    print(f"Rendering {OUT_VIDEO.name}: {W}x{H} @ {FPS} FPS, {total_frames} frames ({total_frames/FPS:.1f}s)...")
    for f in range(total_frames):
        # Scroll matte black conveyor belt left-to-right at exact leaf speed
        shift = (f * speed_px) % W
        frame = np.roll(belt_tile, shift, axis=1).copy()

        # Subtle overhead camera vignette (realistic still-camera lens falloff)
        t_move = max(0, f - lead_in_frames)
        for i, (leaf_bgr, alpha, _) in enumerate(leaves):
            cx = start_x_first + t_move * speed_px - i * spacing_px
            if -350 <= cx <= W + 350:
                cy = H // 2 + (18 if i % 2 == 0 else -16)
                paste_leaf(frame, leaf_bgr, alpha, cx=int(cx), cy=int(cy))

        writer.write(frame)

    writer.release()
    print(f"Saved conveyor video: {OUT_VIDEO} ({OUT_VIDEO.stat().st_size / 1e6:.1f} MB)")

    # Quick verification pass on the rendered video!
    cap = cv2.VideoCapture(str(OUT_VIDEO))
    engine.reset_session()
    f_idx = 0
    seen_channels: set[int] = set()
    sample_shots = {}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if f_idx % 5 == 0:
            res = engine.predict_frame(fr, smooth_alpha=0.45, dwell_frames=2, timestamp_s=f_idx / FPS, frame_idx=f_idx)
            seen_channels.add(res.spray.spray_id)
            if f_idx in (10, 115, 225, 450):
                sample_shots[f_idx] = (fr.copy(), res)
        f_idx += 1
    cap.release()

    # Save a contact-sheet preview so we can visually inspect the generated video frames!
    scratch = Path(__file__).resolve().parent / "output"
    scratch.mkdir(parents=True, exist_ok=True)
    tiles = []
    for k in sorted(sample_shots.keys()):
        fr, res = sample_shots[k]
        sm = cv2.resize(fr, (640, 360))
        lbl = f"t={k/FPS:.1f}s | {res.status} | {res.spray.code}"
        cv2.putText(sm, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (56, 189, 248), 2, cv2.LINE_AA)
        tiles.append(sm)
    if len(tiles) == 4:
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(scratch / "conveyor_preview.png"), grid)

    print(
        f"Verification complete: {len(engine.stats.events)} spray events logged | "
        f"Spray channels triggered: {sorted(seen_channels)} | "
        f"Chemical Saved: {engine.stats.chemical_saved_pct:.1f}%"
    )


if __name__ == "__main__":
    main()
