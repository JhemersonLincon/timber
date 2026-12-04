import argparse
import matplotlib as plt
import numpy as np

def system_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/test_images", required=False)
    return parser.parse_args()
    
def plot_histogram(ax: plt.Axes, data: np.ndarray, title: str, xlabel: str, ylabel: str) -> None:
    bins = min(30, max(10, int(np.sqrt(len(data)))))
    ax.hist(data, bins=bins, color="#4C78A8", edgecolor="white", alpha=0.85)

    mean_val = float(np.mean(data))
    q1, median_val, q3 = (float(v) for v in np.percentile(data, [25, 50, 75]))

    ax.axvline(mean_val, color="#D62728", linestyle="-", linewidth=2.0, label=f"Média: {mean_val:.1f}")
    ax.axvline(median_val, color="#1F77B4", linestyle="--", linewidth=1.8, label=f"Mediana (Q2): {median_val:.1f}")
    ax.axvline(q1, color="#FF7F0E", linestyle=":", linewidth=1.6, label=f"Q1 (25%): {q1:.1f}")
    ax.axvline(q3, color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Q3 (75%): {q3:.1f}")

    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)
    