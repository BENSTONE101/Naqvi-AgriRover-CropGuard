"""Generate a crisp anti-aliased multi-resolution CropGuard AI icon (.ico & .png)."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent / "assets"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Render at 4x supersampling (1024x1024) for buttery-smooth anti-aliased curves
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Dark rounded badge with cyan border
    d.rounded_rectangle([48, 48, S - 48, S - 48], radius=210, fill=(11, 17, 32, 255), outline=(56, 189, 248, 255), width=32)

    # Smooth curved leaf polygon (parametric lens curve rotated 45 deg)
    pts = []
    cx, cy = 500, 520
    a, b = 330, 175
    ang = -math.pi / 4.0
    ca, sa = math.cos(ang), math.sin(ang)
    for i in range(60):
        t = (i / 60.0) * 2 * math.pi
        lx = a * math.cos(t)
        ly = b * math.sin(t) * (1.0 - 0.18 * abs(math.cos(t)))
        rx = cx + lx * ca - ly * sa
        ry = cy + lx * sa + ly * ca
        pts.append((rx, ry))
    d.polygon(pts, fill=(16, 185, 129, 255))

    # Crisp midrib & veins
    d.line([(265, 755), (725, 295)], fill=(236, 253, 245, 235), width=26)
    d.line([(410, 610), (390, 445)], fill=(236, 253, 245, 190), width=16)
    d.line([(530, 490), (675, 515)], fill=(236, 253, 245, 190), width=16)
    d.line([(480, 540), (465, 405)], fill=(236, 253, 245, 165), width=13)

    # Precision targeting reticle + droplet center
    tx, ty, r = 590, 435, 138
    d.ellipse([tx - r, ty - r, tx + r, ty + r], outline=(56, 189, 248, 255), width=22)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        p1 = (tx + dx * (r - 36), ty + dy * (r - 36))
        p2 = (tx + dx * (r + 44), ty + dy * (r + 44))
        d.line([p1, p2], fill=(56, 189, 248, 255), width=22)
    d.ellipse([tx - 26, ty - 26, tx + 26, ty + 26], fill=(245, 158, 11, 255))

    final_256 = img.resize((256, 256), Image.Resampling.LANCZOS)
    png_path = OUT_DIR / "cropguard_icon.png"
    ico_path = OUT_DIR / "cropguard_icon.ico"
    final_256.save(png_path)
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"Created supersampled icon: {ico_path}")


if __name__ == "__main__":
    main()
