#!/usr/bin/env python3
"""
Optimise the 14-turbine layout within a 2 km × 2 km site using FLORIS.

This script loads the existing FLORIS configuration and a wind-rose CSV,
constructs a WindRose object for frequency-weighted power calculations, and
invokes the scipy-based layout optimiser included with FLORIS. The objective is
to maximise annual energy production, which is equivalent to minimising wake
losses for the specified inflow statistics. A minimum turbine spacing of 3 rotor
diameters is enforced by default.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from floris import FlorisModel, WindRose
from floris.optimization.layout_optimization.layout_optimization_scipy import (
    LayoutOptimizationScipy,
)


REQUIRED_WIND_ROSE_COLUMNS = {
    "direction_center_deg",
    "frequency",
    "mean_speed",
    "ti",
}
DEFAULT_FALLBACK_TI = 0.08
HOURS_PER_YEAR = 8760.0

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CFG = SCRIPT_DIR / "floris_realistic.yaml"
DEFAULT_WIND_ROSE = SCRIPT_DIR.parent / "output" / "burnie_sector_stats.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimise the turbine layout inside the 2 km × 2 km boundary."
    )
    parser.add_argument(
        "--cfg",
        type=Path,
        default=DEFAULT_CFG,
        help="Path to the FLORIS YAML configuration (default: %(default)s).",
    )
    parser.add_argument(
        "--wind-rose",
        type=Path,
        default=DEFAULT_WIND_ROSE,
        help="CSV containing sector-wise direction, frequency, mean speed, and TI.",
    )
    parser.add_argument(
        "--ws-step",
        type=float,
        default=0.5,
        help="Wind-speed bin width (m/s) used to embed the wind rose into FLORIS.",
    )
    parser.add_argument(
        "--min-spacing-d",
        type=float,
        default=3.0,
        help="Minimum turbine spacing enforced by the optimiser, in rotor diameters.",
    )
    parser.add_argument(
        "--box-width",
        type=float,
        default=2000.0,
        help="Width of the optimisation boundary in metres (default: 2000.0).",
    )
    parser.add_argument(
        "--box-height",
        type=float,
        default=2000.0,
        help="Height of the optimisation boundary in metres (default: 2000.0).",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="SLSQP",
        help="SciPy solver to use for optimisation (default: %(default)s).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=250,
        help="Maximum number of solver iterations.",
    )
    parser.add_argument(
        "--ftol",
        type=float,
        default=1e-8,
        help="Relative tolerance for the optimisation convergence criterion.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional path to save the optimised layout (CSV with x_m,y_m columns).",
    )
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=None,
        help="Optional path to save the optimisation trace (per evaluation positions).",
    )
    parser.add_argument(
        "--trace-plot",
        type=Path,
        default=None,
        help="Optional path to save a figure of the layout evolution and AEP gains.",
    )
    return parser.parse_args()


def load_wind_rose(csv_path: Path, ws_step: float) -> WindRose:
    if ws_step <= 0:
        raise ValueError("--ws-step must be positive.")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_WIND_ROSE_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            f"Wind-rose file {csv_path} is missing required columns: {sorted(missing)}"
        )

    df = df.sort_values("direction_center_deg").reset_index(drop=True)
    if not np.all(np.diff(df["direction_center_deg"]) > 0):
        raise ValueError(
            "Wind directions must be strictly increasing to build a WindRose."
        )

    if df["frequency"].sum() <= 0:
        raise ValueError("Wind-rose frequencies must sum to a positive value.")

    if "ti" not in df or df["ti"].isna().all():
        df["ti"] = DEFAULT_FALLBACK_TI
    df["ti"] = df["ti"].fillna(DEFAULT_FALLBACK_TI)

    directions = df["direction_center_deg"].to_numpy(dtype=float)
    ti_values = df["ti"].to_numpy(dtype=float)

    ws_min = df["mean_speed"].min()
    ws_max = df["mean_speed"].max()
    ws_start = math.floor(ws_min / ws_step) * ws_step
    ws_stop = math.ceil(ws_max / ws_step) * ws_step
    n_bins = int(round((ws_stop - ws_start) / ws_step)) + 1
    wind_speeds = ws_start + np.arange(n_bins) * ws_step

    freq_table = np.zeros((len(directions), len(wind_speeds)), dtype=float)
    ti_table = np.repeat(ti_values[:, None], len(wind_speeds), axis=1)

    freq_raw = df["frequency"].to_numpy(dtype=float)
    for row_idx, mean_speed in enumerate(df["mean_speed"].to_numpy(dtype=float)):
        speed_idx = int(np.argmin(np.abs(wind_speeds - mean_speed)))
        freq_table[row_idx, speed_idx] += freq_raw[row_idx]

    total_freq = freq_table.sum()
    if total_freq <= 0:
        raise ValueError("Frequency table normalisation failed (all zero entries).")
    freq_table /= total_freq

    return WindRose(
        wind_directions=directions,
        wind_speeds=wind_speeds,
        ti_table=ti_table,
        freq_table=freq_table,
    )


def evaluate_layout(
    cfg_path: Path,
    wind_rose: WindRose,
    layout_x: Iterable[float],
    layout_y: Iterable[float],
) -> Tuple[float, float]:
    fmodel = FlorisModel(cfg_path)
    layout_x = [float(x) for x in layout_x]
    layout_y = [float(y) for y in layout_y]
    fmodel.set(layout_x=layout_x, layout_y=layout_y)

    wind_directions, wind_speeds, ti_values, freq, _, _ = wind_rose.unpack()
    freq = np.asarray(freq, dtype=float)
    freq_sum = float(freq.sum())
    if freq_sum <= 0:
        raise ValueError("WindRose unpack() returned zero-sum frequencies.")
    freq /= freq_sum

    expected_with = 0.0
    expected_nowake = 0.0

    for wd, ws, ti, weight in zip(wind_directions, wind_speeds, ti_values, freq):
        fmodel.set(
            layout_x=layout_x,
            layout_y=layout_y,
            wind_directions=[float(wd)],
            wind_speeds=[float(ws)],
            turbulence_intensities=[float(ti)],
            wind_data=None,
        )
        fmodel.run()
        farm_with = float(np.squeeze(fmodel.get_farm_power()))
        fmodel.run_no_wake()
        farm_nowake = float(np.squeeze(fmodel.get_farm_power()))
        expected_with += weight * farm_with
        expected_nowake += weight * farm_nowake

    return expected_with, expected_nowake


def min_pairwise_distance(layout_x: Iterable[float], layout_y: Iterable[float]) -> float:
    points = np.column_stack((np.asarray(layout_x, dtype=float), np.asarray(layout_y, dtype=float)))
    diff = points[:, None, :] - points[None, :, :]
    dist_sq = np.sum(diff**2, axis=-1)
    np.fill_diagonal(dist_sq, np.inf)
    return float(np.sqrt(dist_sq.min()))


def format_layout_table(
    initial_x: np.ndarray,
    initial_y: np.ndarray,
    optimised_x: np.ndarray,
    optimised_y: np.ndarray,
) -> str:
    df = pd.DataFrame(
        {
            "turbine": np.arange(1, len(initial_x) + 1),
            "x_initial_m": initial_x,
            "y_initial_m": initial_y,
            "x_optimised_m": optimised_x,
            "y_optimised_m": optimised_y,
        }
    )
    return df.to_string(index=False, float_format=lambda v: f"{v:8.1f}")


class RecordingLayoutOptimization(LayoutOptimizationScipy):
    """Layout optimiser that records every evaluation for downstream visualisation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.trace: list[dict[str, object]] = []
        self.best_trace: list[dict[str, object]] = []
        self._best_rel_aep: float = -np.inf

    def _obj_func(self, locs) -> float:
        obj_val = super()._obj_func(locs)
        layout_x = np.asarray(self.x, dtype=float)
        layout_y = np.asarray(self.y, dtype=float)

        rel_aep = -float(obj_val)
        gain_pct = 100.0 * (rel_aep - 1.0)
        record = {
            "eval": len(self.trace),
            "layout_x": layout_x.copy(),
            "layout_y": layout_y.copy(),
            "rel_aep": rel_aep,
            "gain_pct": gain_pct,
        }

        if rel_aep > self._best_rel_aep + 1e-12:
            self._best_rel_aep = rel_aep
            record["is_best"] = True
            self.best_trace.append({**record})
        else:
            record["is_best"] = False

        self.trace.append(record)
        return obj_val


def write_trace_csv(trace: list[dict[str, object]], csv_path: Path) -> None:
    """Persist the optimisation trace as a tidy turbine-level CSV."""
    rows = []
    for entry in trace:
        eval_idx = int(entry["eval"])
        rel_aep = float(entry["rel_aep"])
        gain_pct = float(entry["gain_pct"])
        layout_x = np.asarray(entry["layout_x"], dtype=float)
        layout_y = np.asarray(entry["layout_y"], dtype=float)
        for t_idx, (x_val, y_val) in enumerate(zip(layout_x, layout_y), start=1):
            rows.append(
                {
                    "evaluation": eval_idx,
                    "turbine": t_idx,
                    "x_m": x_val,
                    "y_m": y_val,
                    "relative_aep": rel_aep,
                    "aep_gain_pct": gain_pct,
                    "is_best": bool(entry["is_best"]),
                }
            )
    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def plot_trace(
    trace: list[dict[str, object]],
    best_trace: list[dict[str, object]],
    boundary: list[tuple[float, float]],
    save_path: Path,
) -> None:
    """Save a two-panel figure illustrating layout evolution during optimisation."""
    if not trace:
        raise ValueError("Trace is empty – cannot render optimisation figure.")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    fig, (ax_layout, ax_metric) = plt.subplots(1, 2, figsize=(12, 6))

    boundary_rect = Rectangle(
        boundary[0],
        boundary[1][0] - boundary[0][0],
        boundary[2][1] - boundary[1][1],
        linewidth=1.5,
        edgecolor="black",
        facecolor="none",
        linestyle="--",
    )
    ax_layout.add_patch(boundary_rect)

    if best_trace:
        norm = Normalize(vmin=best_trace[0]["eval"], vmax=best_trace[-1]["eval"])
        cmap = plt.cm.viridis
        for entry in best_trace[:-1]:
            color = cmap(norm(entry["eval"]))
            ax_layout.scatter(
                entry["layout_x"],
                entry["layout_y"],
                c=[color],
                s=25,
                alpha=0.45,
            )
        # Highlight the final layout distinctly.
        final_entry = best_trace[-1]
        ax_layout.scatter(
            final_entry["layout_x"],
            final_entry["layout_y"],
            c="crimson",
            s=60,
            label="Optimised",
            linewidths=0.8,
            edgecolors="black",
        )
        # Outline the initial layout.
        initial_entry = best_trace[0]
        ax_layout.scatter(
            initial_entry["layout_x"],
            initial_entry["layout_y"],
            facecolors="none",
            edgecolors="#1f77b4",
            s=60,
            linewidths=1.0,
            label="Initial",
        )
    else:
        # Fallback: only initial/final available.
        first = trace[0]
        last = trace[-1]
        ax_layout.scatter(
            first["layout_x"],
            first["layout_y"],
            facecolors="none",
            edgecolors="#1f77b4",
            s=60,
            linewidths=1.0,
            label="Initial",
        )
        ax_layout.scatter(
            last["layout_x"],
            last["layout_y"],
            c="crimson",
            s=60,
            linewidths=0.8,
            edgecolors="black",
            label="Optimised",
        )

    ax_layout.set_title("Layout evolution (best-so-far positions)")
    ax_layout.set_xlabel("x (m)")
    ax_layout.set_ylabel("y (m)")
    ax_layout.set_aspect("equal", adjustable="box")
    ax_layout.grid(alpha=0.25)
    ax_layout.legend()

    evals = [int(entry["eval"]) for entry in trace]
    gains = [float(entry["gain_pct"]) for entry in trace]
    ax_metric.plot(evals, gains, color="#bbbbbb", label="All evaluations")

    if best_trace:
        best_evals = [int(entry["eval"]) for entry in best_trace]
        best_gains = [float(entry["gain_pct"]) for entry in best_trace]
        ax_metric.step(
            best_evals,
            best_gains,
            where="post",
            color="#205D38",
            linewidth=2,
            label="Best-so-far",
        )

    ax_metric.set_xlabel("Objective evaluations")
    ax_metric.set_ylabel("AEP gain (%) vs baseline")
    ax_metric.grid(alpha=0.3)
    ax_metric.legend()
    ax_metric.set_title("Objective convergence")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg_path = args.cfg.resolve()
    wind_rose_path = args.wind_rose.resolve()

    print(f"Loading FLORIS config: {cfg_path}")
    print(f"Loading wind rose:     {wind_rose_path}")
    wind_rose = load_wind_rose(wind_rose_path, ws_step=args.ws_step)

    fmodel = FlorisModel(cfg_path)
    initial_x = np.asarray(fmodel.layout_x, dtype=float)
    initial_y = np.asarray(fmodel.layout_y, dtype=float)
    fmodel.set(wind_data=wind_rose)

    rotor_diameter = float(fmodel.core.farm.rotor_diameters_sorted[0][0])
    min_dist_m = args.min_spacing_d * rotor_diameter
    print(f"Rotor diameter: {rotor_diameter:.1f} m  → enforced min spacing: {min_dist_m:.1f} m")

    boundary = [
        (0.0, 0.0),
        (args.box_width, 0.0),
        (args.box_width, args.box_height),
        (0.0, args.box_height),
    ]

    opt_options = {
        "maxiter": args.max_iter,
        "disp": True,
        "ftol": args.ftol,
    }

    optimiser = RecordingLayoutOptimization(
        fmodel=fmodel,
        boundaries=boundary,
        min_dist=min_dist_m,
        solver=args.solver,
        optOptions=opt_options,
    )

    opt_layout_x, opt_layout_y = optimiser.optimize()
    opt_layout_x = np.asarray(opt_layout_x, dtype=float)
    opt_layout_y = np.asarray(opt_layout_y, dtype=float)

    baseline_power_wake, baseline_power_nowake = evaluate_layout(
        cfg_path, wind_rose, initial_x, initial_y
    )
    optimised_power_wake, optimised_power_nowake = evaluate_layout(
        cfg_path, wind_rose, opt_layout_x, opt_layout_y
    )

    baseline_aep = baseline_power_wake * HOURS_PER_YEAR
    baseline_aep_nowake = baseline_power_nowake * HOURS_PER_YEAR
    optimised_aep = optimised_power_wake * HOURS_PER_YEAR
    optimised_aep_nowake = optimised_power_nowake * HOURS_PER_YEAR

    baseline_loss_pct = 100.0 * (1.0 - baseline_aep / baseline_aep_nowake)
    optimised_loss_pct = 100.0 * (1.0 - optimised_aep / optimised_aep_nowake)
    aep_gain_pct = 100.0 * (optimised_aep / baseline_aep - 1.0)

    print("\nOptimisation summary")
    print("--------------------")
    print(f"Baseline AEP (wake):      {baseline_aep / 1e9:8.3f} GWh")
    print(f"Baseline wake losses:     {baseline_loss_pct:8.3f} %")
    print(f"Optimised AEP (wake):     {optimised_aep / 1e9:8.3f} GWh")
    print(f"Optimised wake losses:    {optimised_loss_pct:8.3f} %")
    print(f"AEP improvement:          {aep_gain_pct:8.3f} %")

    achieved_min_dist = min_pairwise_distance(opt_layout_x, opt_layout_y)
    print(
        f"Minimum spacing achieved: {achieved_min_dist:8.2f} m "
        f"({achieved_min_dist / rotor_diameter:5.2f} D)"
    )

    print("\nLayout comparison (metres)")
    print("--------------------------")
    print(format_layout_table(initial_x, initial_y, opt_layout_x, opt_layout_y))

    if args.export_csv:
        export_path = args.export_csv.resolve()
        layout_df = pd.DataFrame(
            {"x_m": opt_layout_x, "y_m": opt_layout_y}
        )
        export_path.parent.mkdir(parents=True, exist_ok=True)
        layout_df.to_csv(export_path, index=False)
        print(f"\nOptimised layout written to: {export_path}")

    if args.trace_csv:
        trace_csv = args.trace_csv.resolve()
        write_trace_csv(optimiser.trace, trace_csv)
        print(f"Optimisation trace written to: {trace_csv}")

    if args.trace_plot:
        trace_plot = args.trace_plot.resolve()
        plot_trace(optimiser.trace, optimiser.best_trace, boundary, trace_plot)
        print(f"Optimisation trace figure saved to: {trace_plot}")


if __name__ == "__main__":
    main()
