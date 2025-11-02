"""Visualise per-sector wake impacts from the realistic wind FLORIS run."""

from pathlib import Path
import sys
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from floris import FlorisModel


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    csv_path = base_dir / "output" / "burnie_sector_stats.csv"
    figures_dir = base_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    # Ensure the project root is on the Python path so we can import the driver helpers.
    root_str = str(base_dir)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from realistic_wind.run_realistic_wind import DEFAULT_CFG, load_wind_rose, run_sector

    df = load_wind_rose(csv_path)

    # Ensure FLORIS can resolve the custom turbine library.
    os.environ.setdefault(
        "FLORIS_TURBINE_LIBRARY_PATH", str((Path(DEFAULT_CFG).parent / "turbine_library").resolve())
    )
    cfg_path = Path(DEFAULT_CFG)
    prev_cwd = Path.cwd()
    try:
        os.chdir(cfg_path.parent)
        fmodel = FlorisModel(str(cfg_path))
    finally:
        os.chdir(prev_cwd)

    results = []
    for row in df.itertuples(index=False):
        res = run_sector(
            fmodel,
            direction_deg=row.direction_center_deg,
            wind_speed=row.mean_speed,
            turbulence_intensity=row.ti,
        )
        results.append(res)

    MW = 1e6
    summary_df = pd.DataFrame(
        {
            "sector": df["sector"],
            "direction_deg": df["direction_center_deg"],
            "frequency_pct": df["frequency_norm"] * 100.0,
            "mean_speed": df["mean_speed"],
            "farm_with_MW": [r["farm_with"] / MW for r in results],
            "farm_nowake_MW": [r["farm_nowake"] / MW for r in results],
            "loss_MW": [r["farm_loss"] / MW for r in results],
            "loss_pct": [r["farm_loss_pct"] for r in results],
        }
    )

    # Derived totals for the figure annotations.
    weighted_with = np.sum(summary_df["farm_with_MW"] * df["frequency_norm"])
    weighted_nowake = np.sum(summary_df["farm_nowake_MW"] * df["frequency_norm"])
    weighted_loss = weighted_nowake - weighted_with
    weighted_loss_pct = 100.0 * weighted_loss / weighted_nowake if weighted_nowake > 0 else np.nan

    x = np.arange(len(summary_df))
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Combined frequency and mean-speed plot.
    ax_freq = axes[0]
    freq_color = "#91AEC1"
    speed_color = "#21456F"
    ax_freq.bar(x, summary_df["frequency_pct"], color=freq_color, width=0.6, label="Frequency (%)")
    ax_freq.set_ylabel("Frequency (%)", color="#102A43")
    ax_freq.tick_params(axis="y", labelcolor="#102A43")
    ax_freq.set_title("Burnie sectors – wind climate and wake-related power impacts")
    ax_freq.grid(alpha=0.2, axis="y")

    ax_speed = ax_freq.twinx()
    ax_speed.plot(
        x,
        summary_df["mean_speed"],
        color=speed_color,
        marker="o",
        linewidth=2,
        label="Mean wind speed (m/s)",
    )
    ax_speed.set_ylabel("Mean speed (m/s)", color=speed_color)
    ax_speed.tick_params(axis="y", labelcolor=speed_color)

    freq_handles, freq_labels = ax_freq.get_legend_handles_labels()
    speed_handles, speed_labels = ax_speed.get_legend_handles_labels()
    ax_freq.legend(
        freq_handles + speed_handles,
        freq_labels + speed_labels,
        loc="upper right",
        frameon=False,
    )

    # Farm power with/without wakes and the resulting loss.
    width = 0.35
    nowake_color = "#5AA469"
    wake_color = "#2F4858"
    loss_color = "#C06C84"
    axes[1].bar(
        x - width / 2,
        summary_df["farm_nowake_MW"],
        width,
        label="Farm power (no wake)",
        color=nowake_color,
    )
    axes[1].bar(
        x + width / 2,
        summary_df["farm_with_MW"],
        width,
        label="Farm power (with wakes)",
        color=wake_color,
    )
    ax_loss = axes[1].twinx()
    ax_loss.plot(
        x,
        summary_df["loss_MW"],
        color=loss_color,
        marker="o",
        linewidth=2,
        label="Wake loss (MW)",
    )
    ax_loss.set_ylabel("Wake loss (MW)", color=loss_color)
    ax_loss.tick_params(axis="y", labelcolor=loss_color)

    axes[1].set_ylabel("Farm power (MW)")
    axes[1].grid(alpha=0.2, axis="y")

    # Combine legends from both axes.
    handles, labels = axes[1].get_legend_handles_labels()
    handles_loss, labels_loss = ax_loss.get_legend_handles_labels()
    axes[1].legend(
        handles + handles_loss,
        labels + labels_loss,
        loc="upper right",
        frameon=False,
    )

    axes[1].set_xlabel("Sector")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary_df["sector"].astype(int), rotation=90)

    annotation = (
        f"Weighted farm power (with wakes): {weighted_with:.3f} MW\n"
        f"Weighted farm power (no wake):   {weighted_nowake:.3f} MW\n"
        f"Expected wake loss:              {weighted_loss:.3f} MW ({weighted_loss_pct:.1f}%)"
    )
    axes[1].text(
        0.01,
        0.95,
        annotation,
        transform=axes[1].transAxes,
        fontsize=10,
        va="top",
        ha="left",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            alpha=0.85,
            edgecolor="#E1E5EE",
        ),
    )

    fig.tight_layout()
    output_path = figures_dir / "burnie_sector_wake_losses.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
