"""Fetch and process wind resource data for Burnie, TAS from NASA POWER."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import requests


@dataclass(frozen=True)
class Config:
    latitude: float = -41.055
    longitude: float = 145.903
    start: str = "20240101"
    end: str = "20241231"
    parameters: Tuple[str, ...] = ("WS50M", "WD50M")
    hub_height: float = 112.0
    ref_height: float = 50.0
    alpha: float = 0.2
    n_sectors: int = 72  # 5-degree bins for higher directional resolution
    base_dir: Path = Path(__file__).resolve().parent.parent
    speed_bin_edges: Tuple[float, ...] = (
        0.0,
        2.0,
        4.0,
        6.0,
        8.0,
        10.0,
        12.0,
        14.0,
        16.0,
        18.0,
        float("inf"),
    )
    speed_bin_labels: Tuple[str, ...] = (
        "0–2 m/s",
        "2–4 m/s",
        "4–6 m/s",
        "6–8 m/s",
        "8–10 m/s",
        "10–12 m/s",
        "12–14 m/s",
        "14–16 m/s",
        "16–18 m/s",
        ">18 m/s",
    )
    speed_bin_colors: Tuple[str, ...] = (
        "#3b0f70",
        "#45268c",
        "#3b518b",
        "#2c718e",
        "#21918c",
        "#2db27d",
        "#73d055",
        "#bddf26",
        "#fde725",
        "#fdea80",
    )


def fetch_power_data(cfg: Config) -> pd.DataFrame:
    params = ",".join(cfg.parameters)
    url = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?latitude={cfg.latitude}&longitude={cfg.longitude}"
        f"&start={cfg.start}&end={cfg.end}"
        f"&parameters={params}&community=RE&format=JSON"
    )
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    payload: Dict = response.json()
    meta = payload.get("properties", {})
    data = meta.get("parameter", {})
    if not data:
        raise ValueError("NASA POWER response missing 'parameter' data.")

    frames = []
    for key, series in data.items():
        frame = pd.Series(series, name=key)
        frames.append(frame)
    df = pd.concat(frames, axis=1)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df.sort_index(inplace=True)
    return df


def extrapolate_to_hub(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    factor = (cfg.hub_height / cfg.ref_height) ** cfg.alpha
    df = df.copy()
    speed_col = next((c for c in df.columns if c.startswith("WS")), None)
    if speed_col is None:
        raise ValueError("Wind speed column (WSxxM) not found in dataset.")
    df["wind_speed_hub"] = df[speed_col].astype(float) * factor
    df = df.dropna(subset=[next(c for c in df.columns if c.startswith("WD"))])
    df = df[df["wind_speed_hub"] >= 0.5]
    return df


def sector_centers(cfg: Config) -> np.ndarray:
    step = 360.0 / cfg.n_sectors
    centers = np.mod(np.arange(cfg.n_sectors) * step, 360.0)
    return centers


def assign_sector_indices(df: pd.DataFrame, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    dir_col = next((c for c in df.columns if c.startswith("WD")), None)
    if dir_col is None:
        raise ValueError("Wind direction column (WDxxM) not found in dataset.")
    directions = df[dir_col].astype(float).to_numpy()
    sectors = cfg.n_sectors
    width = 360.0 / sectors

    # Shift directions so that sector 1 is centred on 0° (covers -width/2 to +width/2).
    adjusted = (directions + width / 2.0) % 360.0
    indices = np.floor(adjusted / width).astype(int) + 1  # 1-based sector indices

    # Guard against possible floating point spill-over
    indices = np.clip(indices, 1, sectors)

    centers = sector_centers(cfg)
    return indices, centers


def sector_statistics(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    speeds = df["wind_speed_hub"].to_numpy()

    indices, centers = assign_sector_indices(df, cfg)
    sectors = cfg.n_sectors

    results = []
    total = len(speeds)

    for idx in range(1, sectors + 1):
        mask = indices == idx
        count = mask.sum()
        if count == 0:
            results.append(
                {
                    "sector": idx,
                    "direction_center_deg": float(centers[idx - 1]),
                    "frequency": 0.0,
                    "mean_speed": 0.0,
                    "std_speed": 0.0,
                    "ti": 0.0,
                    "weibull_k": float("nan"),
                    "weibull_c": float("nan"),
                }
            )
            continue

        subset = speeds[mask]
        mean_speed = subset.mean()
        std_speed = subset.std(ddof=0)
        ti = std_speed / mean_speed if mean_speed > 1e-6 else float("nan")

        shape_k = weibull_shape(std_speed, mean_speed)
        scale_c = weibull_scale(shape_k, mean_speed)

        results.append(
            {
                "sector": idx,
                "direction_center_deg": float(centers[idx - 1]),
                "frequency": count / total,
                "mean_speed": mean_speed,
                "std_speed": std_speed,
                "ti": ti,
                "weibull_k": shape_k,
                "weibull_c": scale_c,
            }
        )
    return pd.DataFrame(results)


def sector_speed_bin_frequencies(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    speeds = df["wind_speed_hub"].to_numpy()
    indices, centers = assign_sector_indices(df, cfg)
    total = len(speeds)

    speed_edges = np.asarray(cfg.speed_bin_edges, dtype=float)
    bin_indices = np.digitize(speeds, speed_edges, right=False)
    max_bin = len(speed_edges) - 1
    bin_indices = np.clip(bin_indices, 1, max_bin)

    records = []
    for sector in range(1, cfg.n_sectors + 1):
        sector_mask = indices == sector
        sector_count = sector_mask.sum()
        for bin_id in range(1, max_bin + 1):
            mask = sector_mask & (bin_indices == bin_id)
            freq = mask.sum() / total
            records.append(
                {
                    "sector": sector,
                    "direction_center_deg": float(centers[sector - 1]),
                    "speed_bin": cfg.speed_bin_labels[bin_id - 1],
                    "frequency": freq,
                }
            )
    return pd.DataFrame(records)


def weibull_shape(std_speed: float, mean_speed: float) -> float:
    if mean_speed <= 0.0 or std_speed <= 0.0:
        return float("nan")
    ratio = std_speed / mean_speed
    ratio = max(min(ratio, 10.0), 1e-6)
    return (ratio) ** -1.086


def weibull_scale(shape_k: float, mean_speed: float) -> float:
    if math.isnan(shape_k) or shape_k <= 0.0:
        return float("nan")
    return mean_speed / math.gamma(1.0 + 1.0 / shape_k)


def plot_wind_rose(
    sector_df: pd.DataFrame,
    bin_df: pd.DataFrame,
    cfg: Config,
    output_path: Path,
) -> None:
    sector_df = sector_df.sort_values("sector")
    theta = np.deg2rad(sector_df["direction_center_deg"].to_numpy())
    width = 2 * np.pi / cfg.n_sectors

    pivot = (
        bin_df.pivot(index="sector", columns="speed_bin", values="frequency")
        .reindex(sector_df["sector"])
        .fillna(0.0)
    )
    pivot = pivot.reindex(columns=cfg.speed_bin_labels, fill_value=0.0)
    pivot_percent = pivot * 100.0
    bottom = np.zeros(len(theta))

    fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=(8, 8))

    for label, color in zip(cfg.speed_bin_labels, cfg.speed_bin_colors):
        values = pivot_percent[label].to_numpy()
        ax.bar(
            theta,
            values,
            width=width,
            bottom=bottom,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=label,
        )
        bottom += values

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("Burnie Wind Rose (hub height 112 m)")
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1), title="Speed class")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    cfg = Config()
    hourly_path = cfg.base_dir / "output" / "burnie_wind_hourly.csv"
    sector_path = cfg.base_dir / "output" / "burnie_sector_stats.csv"
    bin_path = cfg.base_dir / "output" / "burnie_sector_speed_bins.csv"
    rose_path = cfg.base_dir / "figures" / "burnie_wind_rose.png"

    df = fetch_power_data(cfg)
    df = extrapolate_to_hub(df, cfg)
    df.to_csv(hourly_path, index_label="timestamp")

    sector_df = sector_statistics(df, cfg)
    sector_df.to_csv(sector_path, index=False)

    bin_df = sector_speed_bin_frequencies(df, cfg)
    bin_df.to_csv(bin_path, index=False)

    plot_wind_rose(sector_df, bin_df, cfg, rose_path)

    overall_mean = df["wind_speed_hub"].mean()
    overall_std = df["wind_speed_hub"].std(ddof=0)
    overall_ti = overall_std / overall_mean if overall_mean > 0 else float("nan")

    print("Generated files:")
    print(" -", hourly_path)
    print(" -", sector_path)
    print(" -", bin_path)
    print(" -", rose_path)
    print(f"Overall mean speed (112 m): {overall_mean:.2f} m/s")
    print(f"Overall std dev (112 m): {overall_std:.2f} m/s")
    print(f"Overall TI estimate: {overall_ti:.2f}")


if __name__ == "__main__":
    main()
