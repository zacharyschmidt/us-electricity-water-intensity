"""Stage 6: fixed-volume hydro series and the freshwater split, for every hydro case.

Fixed volume: each subregion's hydro water is held at
    V = factor x max(hydro generation in the anchor year, 0)
in every year, so reservoir evaporation does not scale with turbine output. The
anchor is the year of the factor's own denominator (config.HYDRO_CASES) and
the two bases agree in that year.

Freshwater: each total is split into six lines that sum to it: thermal
cooling water by EIA water type (fresh, reclaimed, brackish, saline, unknown.
those are shares from data/water_type_shares_by_year.csv), geothermal geofluid, and
hydro, wind and solar counted as fresh. Then
    freshwater       = fresh + reclaimed = total - brackish - saline - unknown - geofluid
    Peer-style fresh = total - brackish - saline   (Peer 2019 counts unknown and geofluid as fresh)

    python -m us_water_intensity.stage6_postprocess
    -> data/hydro_volumes_by_case.csv
       results/national_timeseries_by_case_fixedvol{,_conus}.csv
       results/water_intensity_table_v3_case{X}_fixedvol.csv
       results/water_type_volumes_by_region.csv
       results/freshwater_timeseries_by_case.csv
       results/freshwater_intensity_table_v3_case{X}{,_fixedvol}.csv
       results/freshwater_summaryV3.csv   (headline run = case C2, fixed factor)
"""

import pandas as pd

from us_water_intensity import common, config, td_basis

ANCHOR_YEARS = {k: c.anchor_year for k, c in config.HYDRO_CASES.items()}
LINES = ["fresh", "reclaimed", "brackish", "saline", "unknown", "geofluid"]
VOL_COLS = [f"thermal_{q}" for q in config.WATER_TYPES] + ["thermal_total", "geofluid"]
BASES = {"fixed_factor": "water_ff_m3", "fixed_volume": "water_fv_m3"}
# Subregions absent in 1998-2000 and the region whose row holds their hydro
# generation in those years. their fixed volume is added to that region.
LEGACY_HOST = {"MROE": "RFCW", "RMPA": "NWPP"}

TYPE_VOLUMES_CSV = config.RESULTS / "water_type_volumes_by_region.csv"
FRESHWATER_TS_CSV = config.RESULTS / "freshwater_timeseries_by_case.csv"
FRESHWATER_SUMMARY_CSV = config.RESULTS / "freshwater_summaryV3.csv"


def fixedvol_table_csv(case):
    return config.RESULTS / f"water_intensity_table_v3_case{case.upper()}_fixedvol.csv"


def freshwater_table_csv(case, suffix=""):
    return config.RESULTS / f"freshwater_intensity_table_v3_case{case.upper()}{suffix}.csv"


OUTPUTS = [config.HYDRO_VOLUMES_CSV, config.NATIONAL_TS_FIXEDVOL_CSV, config.NATIONAL_TS_FIXEDVOL_CONUS_CSV,
           *(fixedvol_table_csv(k) for k in config.CASE_ORDER),
           TYPE_VOLUMES_CSV, FRESHWATER_TS_CSV,
           *(freshwater_table_csv(k, s) for k in config.CASE_ORDER for s in ("", "_fixedvol")),
           FRESHWATER_SUMMARY_CSV]


def year_slice(table, year):
    """The rows of `table` for `year`, clamped to the years the table has."""
    return table.loc[table["year"] == common.clamp_year(year, table["year"])]


def in_case_order(df):
    """`case` as a categorical, so sorting on it follows CASE_ORDER."""
    return df.assign(case=lambda d: pd.Categorical(d["case"], config.CASE_ORDER))


# --- Fixed volume -------------------------------------------------------------------

def fixed_volumes_by_case(hydro, gen, base_factors, regions):
    """Per region and case: V = factor x max(anchor-year hydro generation, 0) in m3."""
    cases = pd.DataFrame({"case": config.CASE_ORDER}).assign(anchor_year=lambda df: df["case"].map(ANCHOR_YEARS))
    factors = (pd.concat([common.with_case_hydro(base_factors, hydro, case).assign(case=case)
                          for case in config.CASE_ORDER])
               .rename(columns={"egrid region": "egrid_region", "Hydro": "factor_lpkwh"})
               [["case", "egrid_region", "factor_lpkwh"]])
    anchor_gen = (gen[[config.YEAR, config.ACRONYM, config.HYDRO_COL]]
                  .set_axis(["anchor_year", "egrid_region", "anchor_hydro_mwh"], axis=1)
                  .astype({"anchor_year": float}))
    return (cases.merge(pd.DataFrame({"egrid_region": regions}), how="cross")
            .merge(anchor_gen, on=["anchor_year", "egrid_region"], how="left")
            .merge(factors, on=["case", "egrid_region"], how="left")
            .assign(volume_m3=lambda df: (df["factor_lpkwh"] * df["anchor_hydro_mwh"])
                    .where((df["anchor_hydro_mwh"] > 0) & df["factor_lpkwh"].notna(), 0.0))
            [["egrid_region", "case", "anchor_year", "anchor_hydro_mwh", "factor_lpkwh", "volume_m3"]])


def legacy_volume(vol_case, present):
    """Fixed volume of the absent 1998-2000 subregions, added to their host region."""
    hosted = {host: vol_case[absent] for absent, host in LEGACY_HOST.items() if absent not in present}
    return pd.Series(hosted, dtype=float).reindex(present).fillna(0.0)


def compute(gen, factors, hydro, volumes, td, regions, years):
    """Per region-year-case water (m3) and generation (MWh) on both temporal bases.

    Fuels accumulate in SOURCE_MAPPING order; regional hydro generation is floored at 0.
    """
    vol = volumes.set_index(["case", "egrid_region"])["volume_m3"]
    frames = []
    for year in years:
        gen_year = gen.loc[gen[config.YEAR] == year].set_index(config.ACRONYM)
        present = [r for r in regions if r in gen_year.index]
        G = gen_year.reindex(present).assign(**{config.HYDRO_COL: lambda df: df[config.HYDRO_COL].clip(lower=0.0)})
        for case in config.CASE_ORDER:
            F = common.with_case_hydro(year_slice(factors, year), hydro, case).set_index("egrid region").reindex(present)
            g_tot = w_ff = 0.0
            for gen_col, fuel in config.SOURCE_MAPPING.items():
                g_tot = g_tot + G[gen_col]
                w_ff = w_ff + G[gen_col] * F[fuel]
            nonhydro = w_ff - G[config.HYDRO_COL] * F["Hydro"]
            v = vol.xs(case, level="case").reindex(present) + legacy_volume(vol.xs(case, level="case"), present)
            frames.append(pd.DataFrame({
                "region": present, "case": case, "year": year, "gen_mwh": g_tot.to_numpy(), "td": td(year),
                "water_ff_m3": w_ff.to_numpy(), "water_fv_m3": (nonhydro + v).to_numpy(),
                "intensity_ff": (w_ff / g_tot * td(year)).where(g_tot > 0).to_numpy(),
                "intensity_fv": ((nonhydro + v) / g_tot * td(year)).where(g_tot > 0).to_numpy(),
            }))
    return pd.concat(frames, ignore_index=True)


def national_totals(long, regions):
    """Water, generation and type volumes summed over the subregions with generation, per case-year."""
    sub = long.loc[lambda df: df["region"].isin(regions) & (df["gen_mwh"] > 0)]
    by = sub.groupby(["case", "year"])
    return (by[["gen_mwh", "water_ff_m3", "water_fv_m3", *VOL_COLS]].sum()
            .join(by["td"].first())
            .reset_index()
            .assign(intensity_ff=lambda df: df["water_ff_m3"] / df["gen_mwh"] * df["td"],
                    intensity_fv=lambda df: df["water_fv_m3"] / df["gen_mwh"] * df["td"]))


def regional_table(values_by_region, national_by_year, region_names, regions, years):
    """Region x year table with a National row, in the published layout."""
    return (pd.concat([values_by_region, national_by_year.to_frame(config.NATIONAL).T])
            .reindex(index=regions + [config.NATIONAL], columns=years)
            .set_axis([str(y) for y in years], axis=1)
            .rename_axis("Region")
            .reset_index()
            .assign(**{"Region Name": lambda df: df["Region"].map(lambda r: region_names.get(r, r))})
            [["Region", "Region Name", *(str(y) for y in years)]])


def write_fixed_volume(volumes, long, nat, nat_conus, region_names, regions, years):
    volumes.to_csv(config.HYDRO_VOLUMES_CSV, index=False)
    for df, path in ((nat, config.NATIONAL_TS_FIXEDVOL_CSV), (nat_conus, config.NATIONAL_TS_FIXEDVOL_CONUS_CSV)):
        (pd.DataFrame({"case": df["case"], "year": df["year"],
                       "generation_twh": df["gen_mwh"] / 1e6,
                       "water_use_m3": df["water_fv_m3"],
                       "water_intensity_lpkwh": df["intensity_fv"],
                       "basis": "fixed_volume",
                       "anchor_year": df["case"].map(ANCHOR_YEARS)})
         .pipe(in_case_order)
         .sort_values(["case", "year"])
         .to_csv(path, index=False))
    for case in config.CASE_ORDER:
        values = long.loc[long["case"] == case].pivot(index="region", columns="year", values="intensity_fv")
        nat_case = nat.loc[nat["case"] == case].set_index("year")["intensity_fv"]
        regional_table(values, nat_case, region_names, regions, years).to_csv(fixedvol_table_csv(case), index=False)


# --- Freshwater split ---------------------------------------------------------------

def type_volumes(gen, factors, shares, regions, years):
    """Case-independent thermal water by type and geofluid per region-year (m3).

    Thermal fuels accumulate in THERMAL_FUELS order. A fuel with no generation adds nothing.
    """
    frames = []
    for year in years:
        gen_year = gen.loc[gen[config.YEAR] == year].set_index(config.ACRONYM).rename(columns=config.SOURCE_MAPPING)
        present = [r for r in regions if r in gen_year.index]
        G = gen_year.reindex(present)
        F = year_slice(factors, year).set_index("egrid region").reindex(present)
        S = year_slice(shares, year).set_index(["egrid region", "fuel"])
        total = 0.0
        by_type = {q: 0.0 for q in config.WATER_TYPES}
        for fuel in config.THERMAL_FUELS:
            g = G[fuel]
            keep = g.notna() & (g != 0)
            w = (g * F[fuel]).where(keep, 0.0)
            total = total + w
            s = S.xs(fuel, level="fuel").reindex(present)
            for q in config.WATER_TYPES:
                by_type[q] = by_type[q] + (w * s[q]).where(keep, 0.0)
        geo = G["Geothermal"]
        frames.append(pd.DataFrame({
            "year": year, "geothermal_mwh": geo, "geothermal_factor": F["Geothermal"],
            **{f"thermal_{q}": by_type[q] for q in config.WATER_TYPES},
            "thermal_total": total,
            "geofluid": (geo * F["Geothermal"]).where(geo.notna() & (geo != 0), 0.0),
        }).rename_axis("region").reset_index())
    return pd.concat(frames, ignore_index=True)


def add_lines(df, total_col):
    """The six lines, freshwater and Peer-style fresh (m3), and three intensities."""
    fresh = df[total_col] - (df["thermal_reclaimed"] + df["thermal_brackish"] + df["thermal_saline"]
                             + df["thermal_unknown"] + df["geofluid"])
    out = df.assign(fresh_use_m3=fresh,
                    **{f"{q}_use_m3": df[f"thermal_{q}"] for q in ("reclaimed", "brackish", "saline", "unknown")},
                    geofluid_use_m3=df["geofluid"],
                    freshwater_use_m3=fresh + df["thermal_reclaimed"],
                    peer_style_fresh_use_m3=df[total_col] - df["thermal_brackish"] - df["thermal_saline"])
    return out.assign(**{f"{q}_intensity_lpkwh": (out[f"{q}_use_m3"] / out["gen_mwh"] * out["td"]).where(out["gen_mwh"] > 0)
                         for q in ("freshwater", "peer_style_fresh", "geofluid")})


def lines_table(d, total_col):
    """Generation, water and the lines of one basis, in the published column order."""
    return pd.DataFrame({
        "generation_twh": d["gen_mwh"] / 1e6,
        "water_use_m3": d[total_col],
        "water_intensity_lpkwh": (d[total_col] / d["gen_mwh"] * d["td"]).where(d["gen_mwh"] > 0),
        **{f"{q}_use_m3": d[f"{q}_use_m3"] for q in [*LINES, "freshwater", "peer_style_fresh"]},
        **{f"{q}_intensity_lpkwh": d[f"{q}_intensity_lpkwh"] for q in ("freshwater", "peer_style_fresh", "geofluid")},
    })


def series_frame(nat, scope):
    """Long national series for one scope, both bases."""
    frames = []
    for basis, col in BASES.items():
        d = add_lines(nat, col)
        frames.append(pd.concat([d[["case", "year"]].assign(scope=scope, basis=basis), lines_table(d, col)], axis=1)
                      .assign(freshwater_share=lambda df: df["freshwater_use_m3"] / df["water_use_m3"]))
    return pd.concat(frames, ignore_index=True)


def headline(long, nat, region_names):
    """Freshwater split of the headline run (case C2, fixed factor), regions + National."""
    d = add_lines(pd.concat([long.loc[lambda df: df["case"] == config.HEADLINE_CASE],
                             nat.loc[lambda df: df["case"] == config.HEADLINE_CASE].assign(region=config.NATIONAL)],
                            ignore_index=True), "water_ff_m3")
    ids = pd.DataFrame({"Region": d["region"],
                        "Region Name": d["region"].map(region_names).where(d["region"] != config.NATIONAL, config.NATIONAL),
                        "year": d["year"]})
    return pd.concat([ids, lines_table(d, "water_ff_m3")], axis=1).sort_values(["Region", "year"])


def write_freshwater(long, nat, nat_conus, vols, region_names, regions, years):
    vols.to_csv(TYPE_VOLUMES_CSV, index=False)
    (pd.concat([series_frame(nat, "all"), series_frame(nat_conus, "conus")], ignore_index=True)
     .pipe(in_case_order)
     .sort_values(["scope", "basis", "case", "year"])
     .to_csv(FRESHWATER_TS_CSV, index=False))
    for col, suffix in (("water_ff_m3", ""), ("water_fv_m3", "_fixedvol")):
        for case in config.CASE_ORDER:
            values = (add_lines(long.loc[long["case"] == case], col)
                      .pivot(index="region", columns="year", values="freshwater_intensity_lpkwh"))
            n = add_lines(nat.loc[nat["case"] == case], col).set_index("year")["freshwater_intensity_lpkwh"]
            regional_table(values, n, region_names, regions, years).to_csv(freshwater_table_csv(case, suffix), index=False)
    headline(long, nat, region_names).to_csv(FRESHWATER_SUMMARY_CSV, index=False)


def main():
    gen = common.read_generation()
    factors = common.read_water_factors()
    hydro = common.read_hydro_factors()
    shares = pd.read_csv(config.WATER_TYPE_SHARES_CSV)
    td = td_basis.td_factor_lookup()

    years = sorted(int(y) for y in gen[config.YEAR].unique())
    regions = [r for r in gen[config.ACRONYM].unique() if r != config.NATIONAL]
    conus = [r for r in regions if r not in config.NON_CONUS_SUBS]
    region_names = dict(zip(gen[config.ACRONYM], gen[config.NAME]))
    base_factors = year_slice(factors, factors["year"].max())     # Peer's Hydro is the same in every year

    volumes = fixed_volumes_by_case(hydro, gen, base_factors, regions)
    vols = type_volumes(gen, factors, shares, regions, years)
    long = (compute(gen, factors, hydro, volumes, td, regions, years)
            .merge(vols, on=["region", "year"], how="left", validate="many_to_one"))
    nat, nat_conus = national_totals(long, regions), national_totals(long, conus)
    write_fixed_volume(volumes, long, nat, nat_conus, region_names, regions, years)
    write_freshwater(long, nat, nat_conus, vols, region_names, regions, years)


if __name__ == "__main__":
    main()
