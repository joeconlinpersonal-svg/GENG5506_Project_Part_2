"""
Compute the thrust coefficient curve (Ct) from a given Cp curve.

Inputs (./input):
  - cp_curve.csv        : columns ['wind_speed','cp'] or ['speed_ms','cp']
  - power_curve.csv     : optional, columns ['wind_speed','power_kw'] (or 'speed_ms')
Assumed turbine operating points (edit constants below if needed):
  - CUT_IN = 3.0 m/s
  - RATED  = 10.5 m/s
  - CUT_OUT= 22.5 m/s

Outputs (./output):
  - thrust_curve.csv    : ['wind_speed','ct'] (+ power_kw if available)
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ----------- USER-CONFIGURABLE CONSTANTS -----------
CUT_IN  = 3.0
RATED   = 10.5
CUT_OUT = 22.5

# Taper (Region III) parameters
CT_CO_TARGET = 0.15   # target Ct at cut-out (typ. 0.10–0.20)
TAPER_MODE   = "exp"  # 'exp' or 'linear'
K_SHAPE      = 2.0    # exponential shape (larger -> faster decay)

BETZ_LIMIT = 0.593
# ---------------------------------------------------

def solve_axial_induction_bisection(cp: float) -> float:
    """Solve 4 a (1-a)^2 = cp for a in (0, 0.5) via bisection (robust)."""
    # Guard
    cp = float(np.clip(cp, 0.0, BETZ_LIMIT))
    if cp <= 0.0:
        return 0.0
    lo, hi = 1e-8, 0.499
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_lo  = 4.0 * lo  * (1.0 - lo )**2 - cp
        f_mid = 4.0 * mid * (1.0 - mid)**2 - cp
        if f_lo * f_mid <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)

def load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip().str.lower()
    # Normalize column names
    if "speed_ms" in df.columns and "wind_speed" not in df.columns:
        df = df.rename(columns={"speed_ms": "wind_speed"})
    return df

def compute_ct_from_cp(cp_df: pd.DataFrame) -> pd.DataFrame:
    df = cp_df.copy()
    if "wind_speed" not in df.columns or "cp" not in df.columns:
        raise ValueError("cp_curve.csv must have columns 'wind_speed' and 'cp' (or 'speed_ms' and 'cp').")

    # Clean Cp
    df["cp"] = df["cp"].astype(float).clip(lower=0.0, upper=BETZ_LIMIT)

    # Region masks
    ws = df["wind_speed"].astype(float).values
    region_II  = (ws >= CUT_IN) & (ws <= RATED)
    region_III = (ws >  RATED)  & (ws <= CUT_OUT)
    region_I   = (ws <  CUT_IN)

    # Region II: invert Cp -> a, then Ct = 4 a (1-a)
    a_vals = np.zeros_like(ws, dtype=float)
    for i, (u, cp) in enumerate(zip(ws, df["cp"].values)):
        if region_II[i] and cp > 0.0:
            a_vals[i] = solve_axial_induction_bisection(cp)
        else:
            a_vals[i] = 0.0
    ct_vals = np.zeros_like(ws, dtype=float)
    ct_vals[region_II] = 4.0 * a_vals[region_II] * (1.0 - a_vals[region_II])

    # Interpolate Ct at rated (anchor for taper)
    # Use the last two Region II points to get a smooth Ct at RATED.
    ii_idx = np.where(region_II & (ws >= CUT_IN))[0]
    if ii_idx.size >= 2:
        i2 = ii_idx[-1]
        i1 = ii_idx[-2]
        u1, u2 = ws[i1], ws[i2]
        c1, c2 = ct_vals[i1], ct_vals[i2]
        if u2 != u1:
            t = (RATED - u1) / (u2 - u1)
            ct_rated = c1 + t * (c2 - c1)
        else:
            ct_rated = c2
    else:
        # Fallback if bins are sparse: use max Region II Ct or a typical value
        ct_rated = float(np.nanmax(ct_vals)) if np.any(region_II) else 0.7

    # Region III: taper Ct from ct_rated at RATED to CT_CO_TARGET at CUT_OUT
    for i, u in enumerate(ws):
        if region_III[i]:
            s = (u - RATED) / (CUT_OUT - RATED)
            s = np.clip(s, 0.0, 1.0)
            if TAPER_MODE == "linear":
                ct_vals[i] = ct_rated + (CT_CO_TARGET - ct_rated) * s
            else:  # exponential
                ct_vals[i] = CT_CO_TARGET + (ct_rated - CT_CO_TARGET) * np.exp(-K_SHAPE * s)

    # Region I (below cut-in): Ct ~ 0
    ct_vals[region_I] = 0.0

    # Safety clips
    ct_vals = np.clip(ct_vals, 0.0, 0.95)

    out = df.copy()
    out["ct"] = ct_vals
    return out[["wind_speed", "ct"]]

def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    input_dir = base_dir / "input"
    output_dir = base_dir / "output"
    cp_path = input_dir / "cp_curve.csv"
    power_path = input_dir / "power_curve.csv"
    output_dir.mkdir(exist_ok=True, parents=True)

    cp_df = load_clean_csv(cp_path)
    ct_df = compute_ct_from_cp(cp_df)

    # Optional merge with power for convenience
    if power_path.exists():
        power_df = load_clean_csv(power_path)
        res = power_df.merge(ct_df, on="wind_speed", how="left")
    else:
        res = ct_df

    res.to_csv(output_dir / "thrust_curve.csv", index=False)
    print("Wrote:", output_dir / "thrust_curve.csv")

if __name__ == "__main__":
    main()