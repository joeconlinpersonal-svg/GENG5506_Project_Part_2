#!/usr/bin/env python3
"""
Run the 14-turbine FLORIS scenario with a wind rose.

This script copies the realistic_wind driver but swaps in a 14-turbine layout that fits
inside a 2 km × 2 km project box (two east–west rows). It sweeps across the wind-rose
sectors stored in a CSV (e.g. output/burnie_sector_stats.csv), prints frequency-weighted
power metrics, and renders a hub-height wake plot for a chosen sector.

Usage (from the project root):

    MPLBACKEND=Agg .venv/bin/python 14T_realistic_basic/run_realistic_wind.py \
        --wind-rose output/burnie_sector_stats.csv \
        --plot-sector 9 --save-plot 14T_realistic_basic/plots/sector_9.png

If you omit --save-plot the figure will display interactively (assuming a GUI backend).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from floris import FlorisModel
import floris.layout_visualization as layoutviz
from floris.flow_visualization import visualize_cut_plane


REQUIRED_COLUMNS = {
    "sector",
    "direction_center_deg",
    "frequency",
    "mean_speed",
    "ti",
}

FALLBACK_TI = 0.08  # Used if the wind-rose does not include turbulence intensity.
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CFG = SCRIPT_DIR / "floris_realistic.yaml"
DEFAULT_WIND_ROSE = SCRIPT_DIR.parent / "output" / "burnie_sector_stats.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FLORIS against a wind rose.")
    parser.add_argument(
        "--cfg",
        default=str(DEFAULT_CFG),
        help="Path to the FLORIS YAML configuration (default: %(default)s).",
    )
    parser.add_argument(
        "--wind-rose",
        default=str(DEFAULT_WIND_ROSE),
        help="CSV file containing wind rose statistics (default: %(default)s).",
    )
    parser.add_argument(
        "--plot-sector",
        type=int,
        default=None,
        help=(
            "Sector number (from the CSV 'sector' column) to visualise. "
            "Defaults to the most frequent sector."
        ),
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional filepath to save the hub-height plot instead of showing it.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip interactive plt.show() (useful when saving figures in headless runs).",
    )
    return parser.parse_args()


def load_wind_rose(csv_path: Path) -> pd.DataFrame:
    """Load and validate the wind-rose CSV."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            f"Wind-rose file {csv_path} is missing required columns: {sorted(missing)}"
        )

    df = df.copy()
    if "ti" not in df or df["ti"].isna().all():
        df["ti"] = FALLBACK_TI

    # Normalise frequencies so they sum to one (safeguard against rounding issues).
    total_freq = df["frequency"].sum()
    if total_freq <= 0:
        raise ValueError("Wind-rose frequency column must sum to a positive value.")
    df["frequency_norm"] = df["frequency"] / total_freq
    return df


def run_sector(
    fmodel: FlorisModel,
    direction_deg: float,
    wind_speed: float,
    turbulence_intensity: float,
) -> Dict[str, np.ndarray | float]:
    """Configure FLORIS for one wind sector and return power metrics."""
    fmodel.set(
        wind_directions=[float(direction_deg)],
        wind_speeds=[float(wind_speed)],
        turbulence_intensities=[float(turbulence_intensity)],
    )

    fmodel.run()
    tp_with = np.atleast_1d(fmodel.get_turbine_powers().squeeze()).astype(float)
    farm_with = float(np.squeeze(fmodel.get_farm_power()))

    fmodel.run_no_wake()
    tp_nowake = np.atleast_1d(fmodel.get_turbine_powers().squeeze()).astype(float)
    farm_nowake = float(np.squeeze(fmodel.get_farm_power()))

    tp_loss = tp_nowake - tp_with
    farm_loss = farm_nowake - farm_with
    farm_loss_pct = 100.0 * farm_loss / farm_nowake if farm_nowake > 0 else np.nan

    # Restore wake solution for any follow-up visualisation.
    fmodel.run()

    return {
        "tp_with": tp_with,
        "tp_nowake": tp_nowake,
        "tp_loss": tp_loss,
        "farm_with": farm_with,
        "farm_nowake": farm_nowake,
        "farm_loss": farm_loss,
        "farm_loss_pct": farm_loss_pct,
    }


def render_hub_height_plot(
    fmodel: FlorisModel,
    sector_label: str,
    direction_deg: float,
    wind_speed: float,
    save_path: Path | None = None,
    show_plot: bool = True,
) -> None:
    """Generate the hub-height velocity plot for the current FLORIS state."""
    hub_height = float(fmodel.core.farm.hub_heights[0, 0])
    horizontal_plane = fmodel.calculate_horizontal_plane(
        x_resolution=250,
        y_resolution=150,
        height=hub_height,
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    visualize_cut_plane(
        horizontal_plane,
        ax=ax,
        label_contours=False,
        color_bar=True,
        title=f"Sector {sector_label} – {direction_deg:.0f}° @ {wind_speed:.1f} m/s",
    )
    layoutviz.plot_turbine_rotors(fmodel, ax=ax)
    layoutviz.plot_turbine_labels(fmodel, ax=ax, plotting_dict={"fontsize": 8})
    boundary = Rectangle(
        (0.0, 0.0),
        2000.0,
        2000.0,
        linewidth=1.5,
        edgecolor="black",
        facecolor="none",
        linestyle="--",
        label="2 km boundary",
    )
    ax.add_patch(boundary)

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right")
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    elif show_plot:
        plt.show()
    else:
        plt.close(fig)


def summarise_results(
    df: pd.DataFrame,
    sector_results: Iterable[Dict[str, np.ndarray | float]],
) -> None:
    """Print per-sector and frequency-weighted farm power in MW."""
    MW = 1e6  # W → MW
    print("\n=== FLORIS realistic-wind summary ===")
    print("sector | dir(deg) | freq(%) | speed(m/s) | farm_wake(MW) | farm_nowake(MW) | loss(MW)")
    print("-" * 88)

    farm_with_weighted = 0.0
    farm_nowake_weighted = 0.0

    for row, res in zip(df.itertuples(index=False), sector_results):
        freq_pct = 100.0 * row.frequency_norm
        farm_with_MW = res["farm_with"] / MW
        farm_nowake_MW = res["farm_nowake"] / MW
        farm_loss_MW = res["farm_loss"] / MW
        print(
            f"{row.sector:6d} | {row.direction_center_deg:8.1f} | {freq_pct:7.2f} | "
            f"{row.mean_speed:11.2f} | {farm_with_MW:12.3f} | "
            f"{farm_nowake_MW:14.3f} | {farm_loss_MW:8.3f}"
        )
        farm_with_weighted += res["farm_with"] * row.frequency_norm
        farm_nowake_weighted += res["farm_nowake"] * row.frequency_norm

    farm_loss_weighted = farm_nowake_weighted - farm_with_weighted
    loss_pct = (
        100.0 * farm_loss_weighted / farm_nowake_weighted
        if farm_nowake_weighted > 0
        else np.nan
    )

    print("-" * 88)
    print(
        f"Frequency-weighted farm power (with wakes): {farm_with_weighted / MW:.3f} MW\n"
        f"Frequency-weighted farm power (no-wake):   {farm_nowake_weighted / MW:.3f} MW\n"
        f"Expected wake loss:                        {farm_loss_weighted / MW:.3f} MW "
        f"({loss_pct:.1f}%)"
    )


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.cfg).expanduser().resolve()
    csv_path = Path(args.wind_rose).expanduser().resolve()

    df = load_wind_rose(csv_path)
    fmodel = FlorisModel(str(cfg_path))

    sector_metrics = []
    for row in df.itertuples(index=False):
        metrics = run_sector(
            fmodel,
            direction_deg=row.direction_center_deg,
            wind_speed=row.mean_speed,
            turbulence_intensity=row.ti,
        )
        sector_metrics.append(metrics)

    summarise_results(df, sector_metrics)

    # Choose which sector to visualise.
    if args.plot_sector is None:
        plot_index = df["frequency_norm"].idxmax()
    else:
        matches = df.index[df["sector"] == args.plot_sector]
        if matches.empty:
            raise ValueError(f"plot-sector {args.plot_sector} not present in {csv_path}")
        plot_index = matches[0]

    plot_row = df.iloc[plot_index]
    # Re-run to ensure the FLORIS state matches the plotted sector.
    run_sector(
        fmodel,
        direction_deg=plot_row.direction_center_deg,
        wind_speed=plot_row.mean_speed,
        turbulence_intensity=plot_row.ti,
    )

    render_hub_height_plot(
        fmodel,
        sector_label=str(int(plot_row.sector)),
        direction_deg=plot_row.direction_center_deg,
        wind_speed=plot_row.mean_speed,
        save_path=args.save_plot,
        show_plot=not args.no_show and args.save_plot is None,
    )


if __name__ == "__main__":
    main()
