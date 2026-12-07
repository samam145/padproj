#!/usr/bin/env python3
"""Image conversion and resizing utility (PNG <-> 8-bit grayscale P5 PGM) using Pillow."""

import argparse
from pathlib import Path
from PIL import Image


def save_pgm_p5(img: Image.Image, out_path: Path) -> None:
    """Save a Pillow Image as 8-bit grayscale binary PGM (P5)."""
    gray = img.convert("L")
    w, h = gray.size
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(gray.tobytes())


def load_image(in_path: Path) -> Image.Image:
    """Load PNG/JPG/PGM image via Pillow."""
    return Image.open(in_path)


def cmd_to_pgm(args: argparse.Namespace) -> None:
    img = load_image(Path(args.input)).convert("L")
    if args.width and args.height:
        img = img.resize((args.width, args.height), Image.Resampling.BICUBIC)
    save_pgm_p5(img, Path(args.output))
    print(f"Wrote P5 PGM: {args.output} ({img.size[0]}x{img.size[1]})")


def cmd_to_png(args: argparse.Namespace) -> None:
    img = load_image(Path(args.input)).convert("L")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    print(f"Wrote PNG: {out_path} ({img.size[0]}x{img.size[1]})")


def cmd_resize(args: argparse.Namespace) -> None:
    img = load_image(Path(args.input)).convert("L")
    resized = img.resize((args.width, args.height), Image.Resampling.BICUBIC)
    out_path = Path(args.output)
    if out_path.suffix.lower() == ".pgm":
        save_pgm_p5(resized, out_path)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(out_path)
    print(f"Resized {args.input} -> {out_path} ({args.width}x{args.height})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert between PNG/JPG and 8-bit grayscale P5 PGM, or resize images."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pgm = sub.add_parser("to-pgm", help="Convert any image to 8-bit grayscale P5 PGM")
    p_pgm.add_argument("input", help="Input image path")
    p_pgm.add_argument("output", help="Output .pgm path")
    p_pgm.add_argument("--width", type=int, default=None, help="Optional target width")
    p_pgm.add_argument("--height", type=int, default=None, help="Optional target height")
    p_pgm.set_defaults(func=cmd_to_pgm)

    p_png = sub.add_parser("to-png", help="Convert PGM (or other image) to grayscale PNG")
    p_png.add_argument("input", help="Input .pgm path")
    p_png.add_argument("output", help="Output .png path")
    p_png.set_defaults(func=cmd_to_png)

    p_res = sub.add_parser("resize", help="Resize an image (supports .pgm and .png)")
    p_res.add_argument("input", help="Input image path")
    p_res.add_argument("output", help="Output image path")
    p_res.add_argument("--width", type=int, required=True, help="Target width")
    p_res.add_argument("--height", type=int, required=True, help="Target height")
    p_res.set_defaults(func=cmd_resize)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
