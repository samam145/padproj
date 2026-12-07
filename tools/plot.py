#!/usr/bin/env python3
"""Generate benchmark plots from results/benchmarks.csv into results/plots/."""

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
        reader = csv.DictReader(f)
        for r in reader:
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
                "speedup_kernel": float(r["speedup_kernel"]),
                "speedup_e2e": float(r["speedup_e2e"]),
                "max_diff": int(r["max_diff"]),
                "blur_ms": float(r.get("blur_ms", 0.0)),
                "sobel_ms": float(r.get("sobel_ms", 0.0)),
                "cpu_std_ms": float(r.get("cpu_std_ms", 0.0)),
                "kernel_std_ms": float(r.get("kernel_std_ms", 0.0)),
                "e2e_std_ms": float(r.get("e2e_std_ms", 0.0)),
            })
    return rows


def filter_rows(rows: list[dict], experiment: str) -> list[dict]:
    return [r for r in rows if r["experiment"] == experiment]


def plot_exp1_time_vs_size(rows: list[dict], out_dir: Path) -> None:
    data = filter_rows(rows, "exp1_image_size")
    if not data:
        return
    sizes = sorted({r["image_size"] for r in data})

    def get_vals(version: str, field: str) -> list[float]:
        lookup = {r["image_size"]: r[field] for r in data if r["version"] == version}
        return [lookup[s] for s in sizes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, get_vals("cpu", "cpu_ms"), "o-", linewidth=2, label="CPU")
    ax.plot(sizes, get_vals("naive", "kernel_ms"), "s-", linewidth=2, label="Naive GPU (kernel)")
    ax.plot(sizes, get_vals("tiled", "kernel_ms"), "^-", linewidth=2, label="Tiled+Const GPU (kernel)")
    ax.plot(sizes, get_vals("naive", "e2e_ms"), "s--", alpha=0.8, label="Naive GPU (end-to-end)")
    ax.plot(sizes, get_vals("tiled", "e2e_ms"), "^--", alpha=0.8, label="Tiled+Const GPU (end-to-end)")

    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax.set_xlabel("Image Size (pixels)")
    ax.set_ylabel("Execution Time (ms, log scale)")
    ax.set_title("Experiment 1: Execution Time vs Image Size (ksize=5, block=16x16)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_time_vs_size.png", dpi=200)
    plt.close(fig)


def plot_exp1_speedup_vs_size(rows: list[dict], out_dir: Path) -> None:
    data = filter_rows(rows, "exp1_image_size")
    if not data:
        return
    sizes = sorted({r["image_size"] for r in data})

    def get_vals(version: str, field: str) -> list[float]:
        lookup = {r["image_size"]: r[field] for r in data if r["version"] == version}
        return [lookup[s] for s in sizes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, get_vals("naive", "speedup_kernel"), "s-", linewidth=2, label="Naive (kernel speedup)")
    ax.plot(sizes, get_vals("tiled", "speedup_kernel"), "^-", linewidth=2, label="Tiled+Const (kernel speedup)")
    ax.plot(sizes, get_vals("naive", "speedup_e2e"), "s--", alpha=0.8, label="Naive (end-to-end speedup)")
    ax.plot(sizes, get_vals("tiled", "speedup_e2e"), "^--", alpha=0.8, label="Tiled+Const (end-to-end speedup)")

    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax.set_xlabel("Image Size (pixels)")
    ax.set_ylabel("Speedup over CPU (x)")
    ax.set_title("Experiment 1: Speedup vs Image Size (ksize=5, block=16x16)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_speedup_vs_size.png", dpi=200)
    plt.close(fig)


def plot_exp2_block_size(rows: list[dict], out_dir: Path) -> None:
    data = filter_rows(rows, "exp2_block_size")
    if not data:
        return
    blocks = sorted({r["block"] for r in data})
    x = np.arange(len(blocks))
    width = 0.35

    naive_ms = [next(r["kernel_ms"] for r in data if r["version"] == "naive" and r["block"] == b) for b in blocks]
    tiled_ms = [next(r["kernel_ms"] for r in data if r["version"] == "tiled" and r["block"] == b) for b in blocks]
    naive_std = [next(r["kernel_std_ms"] for r in data if r["version"] == "naive" and r["block"] == b) for b in blocks]
    tiled_std = [next(r["kernel_std_ms"] for r in data if r["version"] == "tiled" and r["block"] == b) for b in blocks]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    b1 = ax.bar(x - width / 2, naive_ms, width, yerr=naive_std, capsize=4, label="Naive GPU")
    b2 = ax.bar(x + width / 2, tiled_ms, width, yerr=tiled_std, capsize=4, label="Tiled+Const GPU")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}x{b}" for b in blocks])
    ax.set_xlabel("Thread Block Size")
    ax.set_ylabel("Kernel Execution Time (ms)")
    ax.set_title("Experiment 2: Kernel Time by Block Size (2048x2048, ksize=5)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp2_block_size.png", dpi=200)
    plt.close(fig)


def plot_exp3_filter_size(rows: list[dict], out_dir: Path) -> None:
    data = filter_rows(rows, "exp3_filter_size")
    if not data:
        return
    ksizes = sorted({r["ksize"] for r in data})
    x = np.arange(len(ksizes))
    width = 0.35

    naive_ms = [next(r["kernel_ms"] for r in data if r["version"] == "naive" and r["ksize"] == k) for k in ksizes]
    tiled_ms = [next(r["kernel_ms"] for r in data if r["version"] == "tiled" and r["ksize"] == k) for k in ksizes]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    b1 = ax.bar(x - width / 2, naive_ms, width, label="Naive GPU")
    b2 = ax.bar(x + width / 2, tiled_ms, width, label="Tiled+Const GPU")

    for idx, k in enumerate(ksizes):
        ratio = naive_ms[idx] / tiled_ms[idx] if tiled_ms[idx] > 0 else 0.0
        top = max(naive_ms[idx], tiled_ms[idx])
        ax.annotate(f"Tiled/Naive: {ratio:.2f}x", xy=(x[idx], top),
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}x{k}" for k in ksizes])
    ax.set_xlabel("Gaussian Filter Size")
    ax.set_ylabel("Kernel Execution Time (ms)")
    ax.set_title("Experiment 3: Kernel Time by Filter Size (2048x2048, block=16x16)")
    ax.set_ylim(0, max(naive_ms) * 1.22)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp3_filter_size.png", dpi=200)
    plt.close(fig)


def plot_exp4_ablation(rows: list[dict], out_dir: Path) -> None:
    data = [r for r in filter_rows(rows, "exp4_naive_vs_tiled") if r["image_size"] == 2048]
    if not data:
        return
    ksizes = sorted({r["ksize"] for r in data})
    x = np.arange(len(ksizes))
    width = 0.25

    naive_blur = [next(r["blur_ms"] for r in data if r["version"] == "naive" and r["ksize"] == k) for k in ksizes]
    tg_blur = [next(r["blur_ms"] for r in data if r["version"] == "tiled_global" and r["ksize"] == k) for k in ksizes]
    tc_blur = [next(r["blur_ms"] for r in data if r["version"] == "tiled" and r["ksize"] == k) for k in ksizes]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x - width, naive_blur, width, label="Naive (Global pixels + Global kernel)")
    b2 = ax.bar(x, tg_blur, width, label="Tiled Only (Shared pixels + Global kernel)")
    b3 = ax.bar(x + width, tc_blur, width, label="Tiled + Const (Shared pixels + __constant__)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}x{k}" for k in ksizes])
    ax.set_xlabel("Gaussian Filter Size")
    ax.set_ylabel("Gaussian Blur Kernel Time (ms)")
    ax.set_title("Experiment 4: Isolating Shared-Memory Tiling vs Constant Memory (2048x2048)")
    ax.set_ylim(0, max(naive_blur) * 1.18)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp4_ablation.png", dpi=200)
    plt.close(fig)


def plot_exp5_stacked_e2e(rows: list[dict], out_dir: Path) -> None:
    data = [r for r in filter_rows(rows, "exp5_kernel_vs_e2e") if r["version"] == "tiled"]
    if not data:
        return
    data.sort(key=lambda r: r["image_size"])
    sizes = [r["image_size"] for r in data]
    x = np.arange(len(sizes))

    h2d_pct, kern_pct, d2h_pct = [], [], []
    for r in data:
        total = max(r["h2d_ms"] + r["kernel_ms"] + r["d2h_ms"], 1e-9)
        h2d_pct.append(100.0 * r["h2d_ms"] / total)
        kern_pct.append(100.0 * r["kernel_ms"] / total)
        d2h_pct.append(100.0 * r["d2h_ms"] / total)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, h2d_pct, label="H2D Transfer (%)")
    ax.bar(x, kern_pct, bottom=h2d_pct, label="GPU Kernels (%)")
    bottom_d2h = [h + k for h, k in zip(h2d_pct, kern_pct)]
    ax.bar(x, d2h_pct, bottom=bottom_d2h, label="D2H Transfer (%)")

    for idx, r in enumerate(data):
        tag = f"e2e {r['speedup_e2e']:.1f}x"
        ax.annotate(tag, xy=(x[idx], 101.5), ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax.set_ylim(0, 114)
    ax.set_xlabel("Image Size (pixels)")
    ax.set_ylabel("Share of End-to-End GPU Time (%)")
    ax.set_title("Experiment 5: End-to-End Breakdown (H2D vs Kernel vs D2H, Tiled ksize=5)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "exp5_stacked_e2e.png", dpi=200)
    plt.close(fig)


def print_summary(rows: list[dict]) -> None:
    print("\n=== Benchmark Summary ===")

    # Exp 3 ratios
    exp3 = filter_rows(rows, "exp3_filter_size")
    if exp3:
        print("\n[Exp 3] Tiled vs Naive kernel ratio (2048x2048, block=16):")
        for k in sorted({r["ksize"] for r in exp3}):
            n_ms = next(r["kernel_ms"] for r in exp3 if r["version"] == "naive" and r["ksize"] == k)
            t_ms = next(r["kernel_ms"] for r in exp3 if r["version"] == "tiled" and r["ksize"] == k)
            print(f"  ksize={k}: naive={n_ms:.4f} ms, tiled={t_ms:.4f} ms, speedup={n_ms / t_ms:.2f}x")

    # Exp 4 Sobel 3x3 & small image
    exp4 = filter_rows(rows, "exp4_naive_vs_tiled")
    if exp4:
        print("\n[Exp 4] Sobel 3x3 & small-image tiling comparison:")
        for sz in sorted({r["image_size"] for r in exp4}):
            sub = [r for r in exp4 if r["image_size"] == sz and r["ksize"] == 3]
            if len(sub) >= 3:
                n = next(r for r in sub if r["version"] == "naive")
                tg = next(r for r in sub if r["version"] == "tiled_global")
                tc = next(r for r in sub if r["version"] == "tiled")
                print(
                    f"  size={sz} k=3 | blur: naive={n['blur_ms']:.4f}, tiled_global={tg['blur_ms']:.4f}, "
                    f"tiled_const={tc['blur_ms']:.4f} | sobel: naive={n['sobel_ms']:.4f}, tiled={tc['sobel_ms']:.4f}"
                )

    # Exp 5 break-even size
    exp5 = [r for r in filter_rows(rows, "exp5_kernel_vs_e2e") if r["version"] == "tiled"]
    if exp5:
        exp5.sort(key=lambda r: r["image_size"])
        breakeven = next((r["image_size"] for r in exp5 if r["speedup_e2e"] >= 1.0), None)
        print("\n[Exp 5] End-to-End break-even analysis (tiled, ksize=5):")
        for r in exp5:
            xfer_pct = 100.0 * (r["h2d_ms"] + r["d2h_ms"]) / max(r["e2e_ms"], 1e-9)
            print(
                f"  size={r['image_size']:4d}: cpu={r['cpu_ms']:8.3f} ms, e2e={r['e2e_ms']:7.3f} ms "
                f"(xfer={xfer_pct:5.1f}%), speedup_e2e={r['speedup_e2e']:6.2f}x"
            )
        print(f"  => First size where GPU beats CPU end-to-end: {breakeven}x{breakeven}" if breakeven else "  => GPU did not beat CPU end-to-end.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots from results/benchmarks.csv.")
    parser.add_argument("--csv", default="results/benchmarks.csv", help="Input benchmark CSV path")
    parser.add_argument("--out-dir", default="results/plots", help="Output directory for PNG plots")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {csv_path} (run `make bench` first)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)
    plot_exp1_time_vs_size(rows, out_dir)
    plot_exp1_speedup_vs_size(rows, out_dir)
    plot_exp2_block_size(rows, out_dir)
    plot_exp3_filter_size(rows, out_dir)
    plot_exp4_ablation(rows, out_dir)
    plot_exp5_stacked_e2e(rows, out_dir)
    print_summary(rows)

    print(f"\nSaved plots to {out_dir}/:")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
