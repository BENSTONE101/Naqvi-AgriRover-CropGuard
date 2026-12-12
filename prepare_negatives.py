"""Download & prepare realistic non-leaf negative samples (Background___No_Leaf).

Combines real-world photography from Imagenette2-160 (94 MB, AWS S3 CDN: everyday indoor/outdoor
objects, people, buildings, electronics, vehicles — zero leaf disease classes) with hard-negative
webcam distractors (green shirts/walls, office desks, text phone screens, skin/face tones).
"""

from __future__ import annotations

import random
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
NEG_DIR = CACHE_DIR / "negatives"
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def make_hard_negative(rng: np.random.Generator, kind: int) -> np.ndarray:
    """Create 288x288 synthetic hard-negative images (green shirts, walls, desks, text screens)."""
    h, w = 288, 288
    if kind == 0:
        # Green fabric / wall with lighting gradient and folds (beats naive HSV green gates!)
        hue = int(rng.integers(38, 88))
        sat = int(rng.integers(55, 190))
        val = int(rng.integers(60, 210))
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[:, :, 0] = hue
        hsv[:, :, 1] = sat
        gx = np.linspace(-35, 35, w)[None, :]
        gy = np.linspace(-25, 25, h)[:, None]
        noise = rng.normal(0, 8, (h, w))
        hsv[:, :, 2] = np.clip(val + gx + gy + noise, 15, 245).astype(np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        for _ in range(int(rng.integers(3, 10))):
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            delta = int(rng.integers(-25, 25))
            c = tuple(int(np.clip(int(bgr[h // 2, w // 2, ch]) + delta, 0, 255)) for ch in range(3))
            cv2.line(bgr, p1, p2, c, int(rng.integers(2, 14)))
        return cv2.GaussianBlur(bgr, (5, 5), 1.2)
    if kind == 1:
        # Indoor desk / wood / neutral wall / dark room
        base = rng.integers(30, 220, size=(3,))
        img = np.full((h, w, 3), base, dtype=np.float32)
        img += rng.normal(0, rng.uniform(3, 16), (h, w, 3))
        if rng.random() < 0.5:
            x_split = int(rng.integers(40, w - 40))
            img[:, x_split:] *= rng.uniform(0.55, 0.9)
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == 2:
        # Smartphone / laptop screen with text UI / dark mode (not a leaf)
        bg = int(rng.integers(15, 45)) if rng.random() < 0.6 else int(rng.integers(215, 248))
        img = np.full((h, w, 3), bg, dtype=np.uint8)
        fg = 220 if bg < 100 else 35
        for y in range(24, h - 24, int(rng.integers(18, 32))):
            cv2.rectangle(img, (20, y), (int(rng.integers(90, w - 20)), y + 8), (fg, fg, fg), -1)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (12, 12, 15), int(rng.integers(8, 22)))
        return cv2.GaussianBlur(img, (3, 3), 0.7)
    # Kind 3: Skin-tone / human face-like blur & clothing block
    skin = np.array([rng.integers(100, 160), rng.integers(135, 190), rng.integers(175, 230)], dtype=np.float32)
    shirt = rng.integers(25, 180, size=(3,)).astype(np.float32)
    img = np.full((h, w, 3), shirt, dtype=np.float32)
    center = (int(rng.integers(90, 198)), int(rng.integers(80, 165)))
    axes = (int(rng.integers(45, 85)), int(rng.integers(55, 100)))
    cv2.ellipse(img, center, axes, 0, 0, 360, skin.tolist(), -1)
    img += rng.normal(0, 9, (h, w, 3))
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (7, 7), 2.0)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_dir = NEG_DIR / "train"
    va_dir = NEG_DIR / "val"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)

    tgz_path = CACHE_DIR / "imagenette2-160.tgz"
    extract_dir = CACHE_DIR / "imagenette2-160"
    if not extract_dir.exists():
        print("Downloading Imagenette2-160 (94 MB real-world non-leaf photographs)...")
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz_path)
        print("Extracting archive...")
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(CACHE_DIR)
        tgz_path.unlink(missing_ok=True)

    # Exclude 'n03000684' (chainsaw - often outdoors with trees) & 'n03445777' (golf ball on grass)
    # Keep cleanly non-foliage real photos: cassette player, church, French horn, garbage truck,
    # gas pump, parachute, dog, fish
    keep_synsets = {"n02979186", "n03028079", "n03394916", "n03417042", "n03425413", "n03888257", "n02102040", "n01440764"}
    rng_py = random.Random(42)

    def export_split(src_split: str, out_dir: Path, limit: int, prefix: str) -> None:
        imgs = []
        for syn in sorted(keep_synsets):
            d = extract_dir / src_split / syn
            if d.exists():
                imgs.extend(sorted(d.glob("*.JPEG")))
        rng_py.shuffle(imgs)
        for k, p in enumerate(imgs[:limit]):
            with Image.open(p) as im:
                im.convert("RGB").save(out_dir / f"{prefix}_{k:04d}.jpg", quality=90)

    export_split("train", tr_dir, 1200, "real_neg")
    export_split("val", va_dir, 200, "real_val")

    rng_np = np.random.default_rng(42)
    for k in range(360):
        bgr = make_hard_negative(rng_np, k % 4)
        cv2.imwrite(str(tr_dir / f"hard_neg_{k:04d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    for k in range(80):
        bgr = make_hard_negative(rng_np, k % 4)
        cv2.imwrite(str(va_dir / f"hard_val_{k:04d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(
        f"Prepared Background___No_Leaf negatives: "
        f"{len(list(tr_dir.glob('*.jpg')))} train | {len(list(va_dir.glob('*.jpg')))} val"
    )


if __name__ == "__main__":
    main()
