"""Combine power and thrust curves into a FLORIS-compatible turbine YAML."""

from pathlib import Path

import pandas as pd
from floris.turbine_library import build_cosine_loss_turbine_dict

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Turbine parameters ---
NAME = "Vestas_V136_3p45MW_user"
HUB_HEIGHT = 112.0  # m
ROTOR_DIAMETER = 136.0  # m
REF_AIR_DENSITY = 1.225  # kg/m^3 (standard sea-level)
REF_TILT = 5.0  # degrees
TSR = 8.0  # tip-speed ratio, approximate default


def load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip().str.lower()
    if "speed_ms" in df.columns and "wind_speed" not in df.columns:
        df = df.rename(columns={"speed_ms": "wind_speed"})
    return df


def main() -> None:
    power_path = INPUT_DIR / "power_curve.csv"
    thrust_path = OUTPUT_DIR / "thrust_curve.csv"

    if not power_path.exists():
        raise FileNotFoundError(f"Missing power curve CSV: {power_path}")
    if not thrust_path.exists():
        raise FileNotFoundError(
            f"Missing thrust curve CSV: {thrust_path}. Run thrust coefficient script first."
        )

    power_df = load_clean_csv(power_path)
    thrust_df = load_clean_csv(thrust_path)
    thrust_df = thrust_df[["wind_speed", "ct"]]

    merged = power_df.merge(thrust_df, on="wind_speed", how="inner")
    if merged.empty:
        raise ValueError("No overlapping wind_speed values between power and thrust curves.")

    turbine_data = {
        "wind_speed": merged["wind_speed"].round(2).tolist(),
        "power": merged["power_kw"].round(2).tolist(),
        "thrust_coefficient": merged["ct"].round(3).tolist(),
    }

    out_path = OUTPUT_DIR / "turbine_v136.yaml"
    build_cosine_loss_turbine_dict(
        turbine_data,
        NAME,
        file_name=str(out_path),
        hub_height=HUB_HEIGHT,
        rotor_diameter=ROTOR_DIAMETER,
        TSR=TSR,
        ref_air_density=REF_AIR_DENSITY,
        ref_tilt=REF_TILT,
    )

    print(f"Turbine YAML saved → {out_path}")


if __name__ == "__main__":
    main()
