"""Stage 5: water intensity by eGRID subregion and year, for every hydro case.

For one subregion and year:

    water (l)      = sum over fuels of  generation (MWh) x 1000 x factor (l/kWh)
    intensity      = water / (total generation (MWh) x 1000)       [l/kWh generated]

Factors come from data/water_factors_by_year.csv (stage 3, years outside 2010-2025
use the nearest year) with the Hydro column replaced by the case's factor from
data/hydro_factors_by_case.csv (stage 4). The National row is total water over
total generation. Intensities carry the T&D factor of us_water_intensity/td_basis.py (1 by default).

    python -m us_water_intensity.stage5_intensity
    -> results/water_intensity_table_v3_case{A,...,D}.csv   regional intensity, one file per case
       results/national_timeseries_by_case.csv            National row, all cases and years
       results/national_timeseries_by_case_conus.csv      same without Alaska and Hawaii
       results/aeo_2025_overlay_by_case.csv               CONUS 2025 from eGRID vs from AEO 2026
       data/generation_and_water_intensity_summaryV3.csv  generation/intensity/water, case C2
       results/water_intensity_tablev3.csv                case C2 intensity, rounded
       results/water_intensity_table_interpolated.csv     the same, every year 1998-2030
"""

import pandas as pd

from us_water_intensity import common, config, td_basis

OVERLAY_CSV = config.RESULTS / "aeo_2025_overlay_by_case.csv"
ROUNDED_CSV = config.RESULTS / "water_intensity_tablev3.csv"
INTERPOLATED_CSV = config.RESULTS / "water_intensity_table_interpolated.csv"


def case_table_csv(case):
    return config.RESULTS / f"water_intensity_table_v3_case{case.upper()}.csv"


OUTPUTS = [*(case_table_csv(k) for k in config.CASE_ORDER),
           config.NATIONAL_TS_CSV, config.NATIONAL_TS_CONUS_CSV, OVERLAY_CSV,
           config.HEADLINE_SUMMARY_CSV, ROUNDED_CSV, INTERPOLATED_CSV]

# Column of the long table -> column name in the wide summary.
WIDE_COLUMNS = {"twh": "Total Generation {year} (TWh)",
                "lpkwh": "Water Intensity {year} (l/kWh)",
                "m3": "Water Use {year} (cubic meters)"}
NATIONAL_COLUMNS = {"twh": "generation_twh", "m3": "water_use_m3", "lpkwh": "water_intensity_lpkwh"}


def clamp_hydro(gen):
    """Regional hydro generation floored at 0: RFCM's pumped storage is a net consumer."""
    return gen.assign(**{config.HYDRO_COL: gen[config.HYDRO_COL].clip(lower=0)})


def year_rows(gen_year, factors, td):
    """Regional rows for one year, then the National row.

    Fuels accumulate in SOURCE_MAPPING order. a fuel with no generation adds nothing.
    """
    regions = gen_year.loc[lambda df: df[config.ACRONYM] != config.NATIONAL].reset_index(drop=True)
    f = factors.set_index("egrid region").reindex(regions[config.ACRONYM]).reset_index(drop=True)
    gen = water = 0
    for gen_col, fuel in config.SOURCE_MAPPING.items():
        g = regions[gen_col]
        keep = g.notna() & (g != 0)
        water = water + (g * 1000 * f[fuel]).where(keep, 0.0)
        gen = gen + g.where(keep, 0.0)
    year = regions[config.YEAR].iloc[0]
    us_gen, us_water = common.sequential_sum(gen), common.sequential_sum(water)
    rows = pd.DataFrame({"Region": regions[config.ACRONYM], "Region Name": regions[config.NAME], "year": year,
                         "twh": gen / 1000000, "lpkwh": water / (gen * 1000) * td, "m3": water / 1000})
    national = pd.DataFrame({"Region": [config.NATIONAL], "Region Name": [config.NATIONAL], "year": [year],
                             "twh": [us_gen / 1000000], "lpkwh": [us_water / (us_gen * 1000) * td],
                             "m3": [us_water / 1000]})
    return pd.concat([rows, national], ignore_index=True)


def intensity_long(gen, factors, td):
    """One row per (Region, year): TWh, l/kWh and m3, plus a National row per year."""
    return pd.concat([year_rows(g, factors.loc[factors["year"] == common.clamp_year(y, factors["year"])], td(y))
                      for y, g in gen.groupby(config.YEAR)], ignore_index=True)


def wide_table(long):
    """Regions (sorted) x per-year triplets, Region Name last (the summaryV3 layout)."""
    years = sorted(long["year"].unique())
    names = long.drop_duplicates("Region").set_index("Region")["Region Name"]
    return (long.pivot(index="Region", columns="year", values=list(WIDE_COLUMNS))
            [[(v, y) for y in years for v in WIDE_COLUMNS]]
            .set_axis([WIDE_COLUMNS[v].format(year=y) for y in years for v in WIDE_COLUMNS], axis=1)
            .reset_index()
            .assign(**{"Region Name": lambda df: df["Region"].map(names)}))


def fill_missing_years(wi, years):
    """Linear interpolation across years; years that have data keep their values."""
    data_years = [y for y in years if y in wi.columns]
    return (wi.reindex(columns=years)
            .interpolate(method="linear", axis=1)
            .drop(columns=data_years)
            .join(wi[data_years])
            [years])


def intensity_table(wide, years):
    """Region, Region Name and one intensity column per year.

    Years without eGRID data (2001-03, 2006, 2008-13, 2015, 2017) are filled by
    linear interpolation between neighbouring years when `years` includes them.
    """
    by_region = wide.set_index("Region")
    wi = by_region.filter(like="Water Intensity").rename(columns=lambda c: int(c.split()[2]))
    return (by_region[["Region Name"]]
            .join(fill_missing_years(wi, years).set_axis([str(y) for y in years], axis=1))
            .reset_index())


def national_rows(long, case):
    """The National row of every year as (case, year, generation_twh, water_use_m3, water_intensity_lpkwh)."""
    return (long.loc[lambda df: df["Region"] == config.NATIONAL]
            .assign(case=case)
            .rename(columns=NATIONAL_COLUMNS)
            [["case", "year", *NATIONAL_COLUMNS.values()]])


def main():
    gen = common.read_generation().pipe(clamp_hydro)
    gen_conus = gen.loc[lambda df: ~df[config.ACRONYM].isin(config.NON_CONUS_SUBS)]
    aeo_2025 = pd.read_csv(config.AEO_2025_GENERATION_CSV, float_precision="round_trip").pipe(clamp_hydro)
    base_factors = common.read_water_factors()
    hydro = common.read_hydro_factors()
    td = td_basis.td_factor_lookup()
    all_years = range(gen[config.YEAR].min(), gen[config.YEAR].max() + 1)

    national, national_conus, overlay = [], [], []
    for case in config.CASE_ORDER:
        factors = common.with_case_hydro(base_factors, hydro, case)
        long = intensity_long(gen, factors, td)
        wide = wide_table(long)
        data_years = sorted(long["year"].unique())
        intensity_table(wide, data_years).to_csv(case_table_csv(case), index=False)
        national.append(national_rows(long, case))

        conus = national_rows(intensity_long(gen_conus, factors, td), case)
        national_conus.append(conus)
        aeo = national_rows(intensity_long(aeo_2025, factors, td), case)
        overlay.append(pd.concat([aeo.assign(source="aeo2026"),
                                  conus.loc[lambda df: df["year"] == config.ANCHOR_YEAR].assign(source="egrid_conus")]))

        if case == config.HEADLINE_CASE:
            wide.to_csv(config.HEADLINE_SUMMARY_CSV, index=False)
            for years, path in ((data_years, ROUNDED_CSV), (all_years, INTERPOLATED_CSV)):
                (intensity_table(wide, years)
                 .rename(columns={"Region": "Acronym", "Region Name": "Subregion name"})
                 .round(2)
                 .to_csv(path, index=False))

    pd.concat(national).to_csv(config.NATIONAL_TS_CSV, index=False)
    pd.concat(national_conus).to_csv(config.NATIONAL_TS_CONUS_CSV, index=False)
    (pd.concat(overlay)
     [["case", "source", *NATIONAL_COLUMNS.values()]]
     .to_csv(OVERLAY_CSV, index=False))


if __name__ == "__main__":
    main()
