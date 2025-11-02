"""Plot C_p, C_t, and power curves against wind speed from CSV inputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip()
    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    input_dir = base_dir / "input"
    output_dir = base_dir / "output"

    cp_df = load_clean_csv(input_dir / "cp_curve.csv").rename(columns={"speed_ms": "wind_speed"})
    ct_df = load_clean_csv(output_dir / "thrust_curve.csv")
    power_df = load_clean_csv(input_dir / "power_curve.csv")

    fig, ax_coeff = plt.subplots(figsize=(12, 6))
    ax_power = ax_coeff.twinx()

    ax_coeff.plot(cp_df["wind_speed"], cp_df["cp"], label="C_p", color="tab:blue")
    ax_coeff.plot(ct_df["wind_speed"], ct_df["ct"], label="C_t", color="tab:orange")
    ax_coeff.set_xlabel("Wind speed (m/s)")
    ax_coeff.set_ylabel("Coefficient")

    ax_power.plot(power_df["wind_speed"], power_df["power_kw"], label="Power (kW)", color="tab:green")
    ax_power.set_ylabel("Power (kW)")

    lines = ax_coeff.get_lines() + ax_power.get_lines()
    labels = [line.get_label() for line in lines]
    ax_coeff.legend(lines, labels, loc="upper left")

    fig.tight_layout()

    figures_dir = base_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    output_path = figures_dir / "combined_curves.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
