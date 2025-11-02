# 14-turbine realistic wind demo

This scenario reuses the realistic wind-rose driver but swaps in a 14-turbine layout
confined to a 2 km × 2 km project box (a 4×4 lattice with two corner turbines removed
to keep spacing consistent while staying inside the boundary).

## Files

- `floris_realistic.yaml` – farm and wake configuration with the 14-turbine 2 km × 2 km layout.
- `run_realistic_wind.py` – driver script that reads a wind-rose CSV and runs FLORIS for each sector.
- `turbine_library/` – contains the custom Vestas V136 definition used by the model.

## Running the demo

```bash
# From the project root (the virtualenv must already be activated)
.venv/bin/python 14T_realistic_basic/run_realistic_wind.py \
    --wind-rose output/burnie_sector_stats.csv \
    --plot-sector 9
```

The script prints frequency-weighted power summaries (in MW) and plots the hub-height
velocity field for the requested sector. Set `--plot-sector` to any value from the
`sector` column, or omit it to visualise the most likely sector automatically.

When running in a headless shell, you can request a saved figure instead of an
interactive window:

```bash
MPLBACKEND=Agg .venv/bin/python 14T_realistic_basic/run_realistic_wind.py \
    --wind-rose output/burnie_sector_stats.csv \
    --save-plot 14T_realistic_basic/plots/sector_max.png --no-show
```

## Adapting to a new wind rose

1. Export your wind statistics to a CSV with the columns:
   `sector`, `direction_center_deg`, `frequency`, `mean_speed`, and (optionally) `ti`.
   The supplied `burnie_sector_stats.csv` is an example.
2. Point the script at your CSV with the `--wind-rose` flag.
3. If you want FLORIS to use different turbulence intensities than the CSV provides,
   supply a `ti` column; otherwise a default of 0.08 is used.

The script reuses the same turbine library, layout, and wake-model settings as the
base case. If you prefer to store the wind-rose data inside a YAML, use the CSV-to-YAML
utility pattern demonstrated in `scripts/build_turbine_json.py` as a template: parse
the CSV, form lists of `wind_directions`, `wind_speeds`, `turbulence_intensities`, and
`wind_frequencies`, and write them into a copy of `floris_realistic.yaml`. For a small
number of sectors the direct CSV approach shown here keeps iteration quick and avoids
editing the configuration repeatedly.
