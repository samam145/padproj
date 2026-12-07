#!/usr/bin/env python3
"""Plot Step 06 extension benchmarks from results/ext_benchmarks.csv into results/plots/."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "experiment": r["experiment"],
                "image_size": int(r["image_size"]),
                "ksize": int(r["ksize"]),
                "block": int(r["block"]),
                "version": r["version"],
                "blur_ms": float(r["blur_ms"]),
                "sobel_ms": float(r["sobel_ms"]),
                "extra_ms": float(r["extra_ms"]),
                "kernel_ms": float(r["kernel_ms"]),
                "e2e_ms": float(r["e2e_ms"]),
                "h2d_ms": float(r["h2d_ms"]),
                "d2h_ms": float(r["d2h_ms"]),
                "max_diff": int(r["max_diff"]),
            })
    return rows


def plot_separable_vs_2d(rows: list[dict], out_dir: Path) -> None:
    by_k = [r for r in rows if r["experiment"] == "ext1_sep_ksize"]
    by_s = [r for r in rows if r["experiment"] == "ext1_sep_size"]
    if not by_k or not by_s:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: Blur kernel time by filter size (2048x2048)
    ksizes = sorted({r["ksize"] for r in by_k})
    x = np.arange(len(ksizes))
    w = 0.25
    for idx, (ver, label) in enumerate([
        ("naive", "2D Naive"),
        ("tiled", "2D Tiled+Const"),
        ("separable", "1D Separable Tiled"),
    ]):
        vals = [next(r["blur_ms"] for r in by_k if r["version"] == ver and r["ksize"] == k) for k in ksizes]
        bars = ax1.bar(x + (idx - 1) * w, vals, w, label=label)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{k}x{k}" for k in ksizes])
    ax1.set_xlabel("Gaussian Filter Size")
    ax1.set_ylabel("Gaussian Blur Kernel Time (ms)")
    ax1.set_title("Separable vs 2D Blur by Filter Size (2048x2048, block=16)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    # Panel B: Blur kernel time across image sizes (ksize=5)
    sizes = sorted({r["image_size"] for r in by_s})
    for ver, label, marker in [
        ("naive", "2D Naive", "s-"),
        ("tiled", "2D Tiled+Const", "^-"),
        ("separable", "1D Separable Tiled", "o-"),
    ]:
        vals = [next(r["blur_ms"] for r in by_s if r["version"] == ver and r["image_size"] == s) for s in sizes]
        ax2.plot(sizes, vals, marker, linewidth=2, label=label)

    ax2.set_xticks(sizes)
    ax2.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax2.set_xlabel("Image Size (pixels)")
    ax2.set_ylabel("Gaussian Blur Kernel Time (ms)")
    ax2.set_title("Separable vs 2D Blur by Image Size (ksize=5, block=16)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "ext1_separable_vs_2d.png", dpi=200)
    plt.close(fig)


def plot_streams_batch(rows: list[dict], out_dir: Path) -> None:
    data = [r for r in rows if r["experiment"] == "ext3_streams"]
    if not data:
        return
    sizes = sorted({r["image_size"] for r in data})
    x = np.arange(len(sizes))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5))
    versions = [
        ("pageable_1stream", "Pageable (1 stream)"),
        ("pinned_1stream", "Pinned (1 stream)"),
        ("pinned_3streams", "Pinned (3 streams overlapped)"),
    ]
    for idx, (ver, label) in enumerate(versions):
        vals = [next(r["e2e_ms"] for r in data if r["version"] == ver and r["image_size"] == s) for s in sizes]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=label)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f} ms", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x{s} (16 imgs)" for s in sizes])
    ax.set_ylabel("Total Batch End-to-End Time (ms)")
    ax.set_title("Extension: Pinned Memory + 3-Stream Batching (ksize=5, block=16)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "ext2_streams_batch.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 06 extension benchmarks.")
    parser.add_argument("--csv", default="results/ext_benchmarks.csv")
    parser.add_argument("--out-dir", default="results/plots")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Extension CSV not found: {csv_path} (run `make bench_ext` first)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(csv_path)

    plot_separable_vs_2d(rows, out_dir)
    plot_streams_batch(rows, out_dir)
    print(f"Saved extension plots to {out_dir}/ext1_separable_vs_2d.png and {out_dir}/ext2_streams_batch.png")


if __name__ == "__main__":
    main()
