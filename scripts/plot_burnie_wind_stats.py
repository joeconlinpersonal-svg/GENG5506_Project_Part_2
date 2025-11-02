"""Produce a multi-metric sector summary plot from burnie_sector_stats.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def load_sector_stats(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip()
    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "output" / "burnie_sector_stats.csv"
    figures_dir = base_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    df = load_sector_stats(data_path)
    sectors = df["sector"]

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 12))

    axes[0].plot(sectors, df["mean_speed"], color="tab:blue", marker="o")
    axes[0].set_ylabel("Mean speed (m/s)")
    axes[0].set_title("Burnie Wind Statistics by Sector")
    axes[0].grid(alpha=0.2)

    axes[1].plot(sectors, df["std_speed"], color="tab:orange", marker="o")
    axes[1].set_ylabel("Std dev (m/s)")
    axes[1].grid(alpha=0.2)

    axes[2].plot(sectors, df["ti"], color="tab:green", marker="o")
    axes[2].set_ylabel("TI (unitless)")
    axes[2].grid(alpha=0.2)

    ax_k = axes[3]
    ax_k.plot(sectors, df["weibull_k"], color="tab:red", marker="o", label="Weibull k")
    ax_k.set_ylabel("Weibull k (shape)")
    ax_k.grid(alpha=0.2)

    ax_c = ax_k.twinx()
    ax_c.plot(sectors, df["weibull_c"], color="tab:purple", marker="s", label="Weibull c")
    ax_c.set_ylabel("Weibull c (scale)")

    ax_k.set_xlabel("Sector")

    lines = ax_k.get_lines() + ax_c.get_lines()
    labels = [line.get_label() for line in lines]
    ax_k.legend(lines, labels, loc="upper right")

    fig.tight_layout()

    output_path = figures_dir / "burnie_sector_stats_overview.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

