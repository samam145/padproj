#!/usr/bin/env python3
"""Analytical profiling companion: effective bandwidth, arithmetic intensity, and timeline chart."""

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_peak_bw_gbps(occ_path: Path) -> float:
    """Extract peak DRAM bandwidth (GB/s) from profiling/occupancy_report.txt."""
    if not occ_path.exists():
        return 320.0  # Tesla T4 theoretical peak fallback
    text = occ_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Peak DRAM Bandwidth \(GB/s\):\s*([0-9.]+)", text)
    return float(m.group(1)) if m else 320.0


def load_benchmarks(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "experiment": r["experiment"],
                "image_size": int(r["image_size"]),
                "ksize": int(r["ksize"]),
                "block": int(r["block"]),
                "version": r["version"],
                "cpu_ms": float(r["cpu_ms"]),
                "kernel_ms": float(r["kernel_ms"]),
                "e2e_ms": float(r["e2e_ms"]),
                "h2d_ms": float(r["h2d_ms"]),
                "d2h_ms": float(r["d2h_ms"]),
                "blur_ms": float(r.get("blur_ms", 0.0)),
                "sobel_ms": float(r.get("sobel_ms", 0.0)),
            })
    return rows


def effective_bw_gbps(num_bytes: float, time_ms: float) -> float:
    if time_ms <= 0.0:
        return 0.0
    return num_bytes / (time_ms * 1e-3) / 1e9


def write_summary(rows: list[dict], peak_bw: float, out_path: Path) -> None:
    lines = []
    lines.append("=== Step 05 Analytical Bandwidth, Arithmetic Intensity & Bottleneck Summary ===")
    lines.append(f"Reference Device Peak DRAM Bandwidth: {peak_bw:.2f} GB/s")
    lines.append("")
    lines.append("--- 1. Arithmetic Intensity (FLOPs / Byte) ---")
    lines.append("Assuming 1B grayscale pixel read + 1B pixel write = 2 B/pixel (ideal tiled reuse):")
    for k in (3, 5, 7):
        taps = k * k
        flops = 2 * taps  # 1 mul + 1 add per tap
        ideal_ai = flops / 2.0
        naive_bytes = taps * 1 + taps * 4 + 1  # uncached pixel reads + float kernel reads + write
        naive_ai = flops / naive_bytes
        lines.append(
            f"  Gaussian {k}x{k}: {flops:3d} FLOPs/px | Ideal (shared+const): {ideal_ai:5.1f} FLOPs/B "
            f"| Uncached naive: {naive_ai:.2f} FLOPs/B"
        )
    lines.append("  Sobel 3x3:    40 FLOPs/px | Ideal (shared):       20.0 FLOPs/B | Uncached naive: 4.00 FLOPs/B")
    lines.append("  (Tesla T4 FP32 ridge point: ~8.1 TFLOP/s / 320 GB/s = ~25.3 FLOPs/B)")
    lines.append("")

    if rows:
        lines.append("--- 2. Effective DRAM Bandwidth & Transfer Share (from results/benchmarks.csv) ---")
        lines.append(
            f"{'Exp':<18} {'Size':>6} {'K':>2} {'Ver':<12} "
            f"{'Blur(ms)':>9} {'BlurBW':>8} {'Sobel(ms)':>10} {'SobBW':>8} "
            f"{'H2D(ms)':>8} {'D2H(ms)':>8} {'Xfer%':>7}"
        )
        selected = [
            r for r in rows
            if (r["experiment"] == "exp1_image_size" and r["version"] in ("naive", "tiled"))
            or (r["experiment"] == "exp3_filter_size" and r["version"] in ("naive", "tiled"))
        ]
        for r in selected:
            n_px = r["image_size"] * r["image_size"]
            stage_bytes = 2.0 * n_px  # 1B read + 1B write per pixel
            blur_bw = effective_bw_gbps(stage_bytes, r["blur_ms"])
            sobel_bw = effective_bw_gbps(stage_bytes, r["sobel_ms"])
            xfer_pct = 100.0 * (r["h2d_ms"] + r["d2h_ms"]) / max(r["e2e_ms"], 1e-9)
            lines.append(
                f"{r['experiment']:<18} {r['image_size']:>6d} {r['ksize']:>2d} {r['version']:<12} "
                f"{r['blur_ms']:>9.4f} {blur_bw:>7.1f}G {r['sobel_ms']:>10.4f} {sobel_bw:>7.1f}G "
                f"{r['h2d_ms']:>8.4f} {r['d2h_ms']:>8.4f} {xfer_pct:>6.1f}%"
            )

        # PCIe effective throughput at 2048x2048 and 4096x4096
        lines.append("")
        lines.append("--- 3. Effective PCIe Transfer Bandwidth (Tiled, ksize=5) ---")
        for sz in (1024, 2048, 4096):
            match = [r for r in rows if r["experiment"] == "exp1_image_size" and r["image_size"] == sz and r["version"] == "tiled"]
            if match:
                r = match[0]
                n_px = float(sz * sz)
                h2d_bw = effective_bw_gbps(n_px, r["h2d_ms"])
                d2h_bw = effective_bw_gbps(2.0 * n_px, r["d2h_ms"])
                lines.append(
                    f"  {sz}x{sz}: H2D={r['h2d_ms']:.3f} ms ({h2d_bw:.2f} GB/s for {n_px/1e6:.2f} MB), "
                    f"D2H={r['d2h_ms']:.3f} ms ({d2h_bw:.2f} GB/s for {2*n_px/1e6:.2f} MB)"
                )
    else:
        lines.append("NOTE: results/benchmarks.csv not found; run `make bench` first for empirical bandwidth rows.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved analytical profiling summary to {out_path}")


def plot_timeline_breakdown(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    exp1_2048 = [r for r in rows if r["experiment"] == "exp1_image_size" and r["image_size"] == 2048]
    naive = next((r for r in exp1_2048 if r["version"] == "naive"), None)
    tiled = next((r for r in exp1_2048 if r["version"] == "tiled"), None)
    if not naive or not tiled:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel A: Horizontal timeline breakdown (2048x2048, ksize=5)
    labels = ["Naive (2048x2048)", "Tiled+Const (2048x2048)"]
    y = np.arange(len(labels))
    h2d = [naive["h2d_ms"], tiled["h2d_ms"]]
    blur = [naive["blur_ms"], tiled["blur_ms"]]
    sobel = [naive["sobel_ms"], tiled["sobel_ms"]]
    d2h = [naive["d2h_ms"], tiled["d2h_ms"]]

    ax1.barh(y, h2d, label="H2D Memcpy")
    ax1.barh(y, blur, left=h2d, label="Gaussian Blur Kernel")
    left_sobel = [a + b for a, b in zip(h2d, blur)]
    ax1.barh(y, sobel, left=left_sobel, label="Sobel Kernel")
    left_d2h = [a + b for a, b in zip(left_sobel, sobel)]
    ax1.barh(y, d2h, left=left_d2h, label="D2H Memcpy")

    for i, r in enumerate((naive, tiled)):
        tot = r["h2d_ms"] + r["blur_ms"] + r["sobel_ms"] + r["d2h_ms"]
        ax1.text(tot + 0.05, y[i], f"{tot:.2f} ms", va="center", fontsize=9, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Time per Run (ms)")
    ax1.set_title("Pipeline Stage Timeline (2048x2048, ksize=5, block=16x16)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Effective DRAM bandwidth (GB/s) for 2048x2048 and 4096x4096
    sizes = [2048, 4096]
    x = np.arange(len(sizes))
    width = 0.2

    def get_bw(ver: str, stage: str) -> list[float]:
        out = []
        for s in sizes:
            r = next(rr for rr in rows if rr["experiment"] == "exp1_image_size" and rr["image_size"] == s and rr["version"] == ver)
            out.append(effective_bw_gbps(2.0 * s * s, r[stage]))
        return out

    ax2.bar(x - 1.5 * width, get_bw("naive", "blur_ms"), width, label="Naive Blur")
    ax2.bar(x - 0.5 * width, get_bw("tiled", "blur_ms"), width, label="Tiled Blur")
    ax2.bar(x + 0.5 * width, get_bw("naive", "sobel_ms"), width, label="Naive Sobel")
    ax2.bar(x + 1.5 * width, get_bw("tiled", "sobel_ms"), width, label="Tiled Sobel")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax2.set_ylabel("Effective DRAM Bandwidth (GB/s)")
    ax2.set_title("Effective Kernel Bandwidth (2B/px ideal traffic, ksize=5)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved timeline & bandwidth chart to {out_path}")


def main() -> None:
    peak_bw = parse_peak_bw_gbps(Path("profiling/occupancy_report.txt"))
    rows = load_benchmarks(Path("results/benchmarks.csv"))
    write_summary(rows, peak_bw, Path("profiling/bandwidth_roofline_summary.txt"))
    plot_timeline_breakdown(rows, Path("profiling/screenshots/profile_timeline_breakdown.png"))


if __name__ == "__main__":
    main()
