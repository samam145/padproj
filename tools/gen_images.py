#!/usr/bin/env python3
"""Generate deterministic grayscale P5 PGM test images in images/in/."""

import math
import random
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from convert import save_pgm_p5


def make_natural(width: int, height: int) -> Image.Image:
    """Create a realistic procedural grayscale landscape photo (sky, sun, mountains, lake)."""
    # Render at up to 1024 base resolution for rich natural detail, then scale smoothly if larger.
    bw = min(width, 1024)
    bh = min(height, 1024)

    img = Image.new("L", (bw, bh), 0)
    px = bytearray(bw * bh)

    horizon = int(bh * 0.62)
    sun_x = bw * 0.72
    sun_y = bh * 0.24
    sun_r = min(bw, bh) * 0.08

    # Smooth sky gradient + sun glow + lake reflection base
    for y in range(bh):
        row_off = y * bw
        if y < horizon:
            t = y / max(1, horizon - 1)
            sky_base = 75.0 + 115.0 * (t ** 0.85)
            for x in range(bw):
                dx = x - sun_x
                dy = y - sun_y
                dist = math.hypot(dx, dy)
                glow = 95.0 * math.exp(-((dist / (sun_r * 2.4)) ** 2))
                cloud = 14.0 * math.sin(x * 0.018 + y * 0.008) * math.cos(x * 0.007 - y * 0.025)
                val = sky_base + glow + cloud
                px[row_off + x] = max(0, min(255, int(round(val))))
        else:
            t = (y - horizon) / max(1, bh - horizon - 1)
            water_base = 140.0 - 85.0 * t
            for x in range(bw):
                ripple = 10.0 * math.sin(y * 0.45 + 3.0 * math.sin(x * 0.02))
                shimmer = 45.0 * math.exp(-(((x - sun_x) / (sun_r * (1.2 + 2.5 * t))) ** 2))
                val = water_base + ripple + shimmer
                px[row_off + x] = max(0, min(255, int(round(val))))

    img = Image.frombytes("L", (bw, bh), bytes(px))
    draw = ImageDraw.Draw(img)

    # Layered mountain ridges with atmospheric perspective
    layers = [
        (0.46, 0.14, 130, 0.008, 1.3),
        (0.52, 0.12, 95, 0.013, 2.7),
        (0.58, 0.08, 55, 0.021, 0.4),
    ]
    for base_frac, amp_frac, shade, freq, phase in layers:
        poly = [(0, horizon)]
        for x in range(0, bw, 2):
            ridge = (
                math.sin(x * freq + phase) * 0.55
                + math.sin(x * freq * 2.3 + phase * 1.7) * 0.30
                + math.sin(x * freq * 5.1 + phase * 0.5) * 0.15
            )
            y = int(bh * (base_frac - amp_frac * (0.5 + 0.5 * ridge)))
            poly.append((x, min(horizon, max(0, y))))
        poly.append((bw - 1, horizon))
        draw.polygon(poly, fill=shade)

    # Soft natural micro-texture
    rng = random.Random(101)
    tex = Image.frombytes("L", (bw, bh), bytes(rng.randint(118, 138) for _ in range(bw * bh)))
    tex = tex.filter(ImageFilter.GaussianBlur(radius=1.0))
    img = ImageChops.add(img, tex, scale=1, offset=-128)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    if (bw, bh) != (width, height):
        img = img.resize((width, height), Image.Resampling.BICUBIC)
    return img


def make_synthetic(width: int, height: int) -> Image.Image:
    """Create a synthetic image with sharp edges: checkerboard + circles + lines."""
    img = Image.new("L", (width, height), 32)
    draw = ImageDraw.Draw(img)

    # Top-left quadrant: sharp checkerboard
    cell = max(8, min(width, height) // 24)
    half_w = width // 2
    half_h = height // 2
    for y in range(0, half_h, cell):
        for x in range(0, half_w, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                draw.rectangle([x, y, min(x + cell - 1, half_w - 1), min(y + cell - 1, half_h - 1)], fill=224)

    # Top-right quadrant: concentric circles
    cx = half_w + half_w // 2
    cy = half_h // 2
    max_r = min(half_w, half_h) * 42 // 100
    for idx, frac in enumerate([1.0, 0.78, 0.56, 0.34, 0.15]):
        r = max(2, int(max_r * frac))
        color = 240 if idx % 2 == 0 else 20
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    # Bottom-left quadrant: crisp horizontal, vertical, and diagonal lines
    step = max(8, min(width, height) // 32)
    lw = max(1, min(width, height) // 256)
    for y in range(half_h + step, height - step, step * 2):
        draw.line([(step, y), (half_w // 2, y)], fill=235, width=lw)
    for x in range(half_w // 2 + step, half_w - step, step * 2):
        draw.line([(x, half_h + step), (x, height - step)], fill=235, width=lw)

    # Bottom-right quadrant: sharp geometric shapes + diagonal stripes
    draw.rectangle(
        [half_w + half_w // 6, half_h + half_h // 6, width - half_w // 6, height - half_h // 6],
        outline=245,
        fill=110,
        width=max(2, lw * 2),
    )
    draw.polygon(
        [
            (half_w + half_w // 2, half_h + half_h // 4),
            (width - half_w // 4, height - half_h // 4),
            (half_w + half_w // 4, height - half_h // 4),
        ],
        fill=240,
    )
    draw.line([(0, height - 1), (width - 1, 0)], fill=255, width=max(2, lw))

    return img


def make_noisy(width: int, height: int) -> Image.Image:
    """Create a noisy grayscale image (smooth shapes + Gaussian noise, sigma=25)."""
    base = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(base)

    # Smooth horizontal gradient background via 1-pixel tall strip resized smoothly
    strip = Image.frombytes("L", (256, 1), bytes(range(256)))
    base = strip.resize((width, height), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(base)

    # Add a few clear foreground shapes so blur denoising + edge detection is easy to evaluate
    draw.rectangle(
        [width // 6, height // 5, width // 2, height * 4 // 5],
        fill=60,
        outline=220,
        width=max(2, min(width, height) // 128),
    )
    cx, cy = width * 3 // 4, height // 2
    r = min(width, height) // 5
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=200)

    # Fast C-accelerated Gaussian noise (centered at 128, sigma=25)
    noise = Image.effect_noise((width, height), 25.0)
    noisy = ImageChops.add(base, noise, scale=1, offset=-128)
    return noisy


def make_debug_16x16() -> Image.Image:
    """Create a 16x16 debug image designed for hand-checking clamp-to-edge borders.

    Layout:
    - Background = 20
    - Top row (y=0) has a bright block at x=0..3 (value 200) to test top-left corner clamping
    - Right edge (x=15) has a bright column at y=10..15 (value 240) to test right/bottom clamping
    - Center bright square x=5..10, y=5..10 (value 180) to test interior blur and Sobel edges
    """
    w, h = 16, 16
    px = bytearray([20] * (w * h))

    # Top-left corner block (4x3)
    for y in range(0, 3):
        for x in range(0, 4):
            px[y * w + x] = 200

    # Center square (6x6)
    for y in range(5, 11):
        for x in range(5, 11):
            px[y * w + x] = 180

    # Bottom-right border strip (2x6) touching x=15 and y=15
    for y in range(10, 16):
        for x in range(14, 16):
            px[y * w + x] = 240

    return Image.frombytes("L", (w, h), bytes(px))


def main() -> None:
    out_dir = Path("images/in")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard 512x512 versions of all 3 image types
    natural_512 = make_natural(512, 512)
    synthetic_512 = make_synthetic(512, 512)
    noisy_512 = make_noisy(512, 512)

    save_pgm_p5(natural_512, out_dir / "natural_512.pgm")
    save_pgm_p5(synthetic_512, out_dir / "synthetic_512.pgm")
    save_pgm_p5(noisy_512, out_dir / "noisy_512.pgm")

    # 2. Odd-size 1001x777 versions of all 3 image types
    save_pgm_p5(make_natural(1001, 777), out_dir / "natural_1001x777.pgm")
    save_pgm_p5(make_synthetic(1001, 777), out_dir / "synthetic_1001x777.pgm")
    save_pgm_p5(make_noisy(1001, 777), out_dir / "noisy_1001x777.pgm")

    # 3. 16x16 debug image for hand border verification
    save_pgm_p5(make_debug_16x16(), out_dir / "debug_16x16.pgm")

    # 4. Square size-scaling versions (64/128/256 for Exp 5 break-even; 512 already written; 1024/2048/4096)
    for sz in (64, 128, 256, 1024, 2048, 4096):
        save_pgm_p5(make_natural(sz, sz), out_dir / f"natural_{sz}.pgm")

    print("Generated test images in images/in/:")
    for p in sorted(out_dir.glob("*.pgm")):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
