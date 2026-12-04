"""Stage 4: hydro water-intensity factors per eGRID subregion under ten allocation cases.

Reservoir evaporation per dam comes from Siddik et al. (2024)
(data/siddik2024/hydro_dam_lookup.csv). Dams are joined to eGRID 2020 hydro
plants (PLNT20) by EIA plant id. factor = sum of allocated evaporation (m3) /
sum of plant generation (MWh) over a subregion, in l/kWh (m3/MWh).

Gross cases (evaporation volume as Siddik reports it):
  a   all evaporation to hydro
  b1  split equally over the dam's NID purposes (1/n)
  b2  0.5 x a
  c1  primary-purpose hydro dams only
Net cases a_net, b1_net, b2_net, c1_net use evaporation minus the land
evapotranspiration the reservoir replaced:
  net_i = area_i [acres] x 4046.86 x (E_i - ET_cf,i) [mm/yr] / 1000
with ET_cf from data/siddik2024/dam_counterfactual_et.csv
(us_water_intensity/tools/build_dam_counterfactual_et.py). dams missing there get ET_cf = 0.
  c2  Peer et al. (2019) regional hydro factor, unchanged
  d   0 (hydro excluded)

A reservoir (NIDID) linked to several plants is counted once (the mean of its
rows) and split across its plants by generation share. Plants with
non-positive 2020 generation (pumped storage net consumers) are excluded.

    python -m us_water_intensity.stage4_hydro_factors  ->  data/hydro_factors_by_case.csv
"""

import pandas as pd

from us_water_intensity import config

OUTPUTS = [config.HYDRO_FACTORS_CSV]

B2_FRACTION = 0.5
VOLUME_COLUMNS = {        # dam volume column -> factor column
    "all_to_hydro_m3": "hydro_a_gross_all",
    "all_to_hydro_eqweight_m3": "hydro_b1_gross_eqweight",
    "gross_primary_m3": "hydro_c1_gross_primary",
    "net_m3": "hydro_a_net_all",
    "net_eqweight_m3": "hydro_b1_net_eqweight",
    "net_primary_m3": "hydro_c1_net_primary",
}
SIDDIK_COLUMNS = {
    "NIDID": "nidid",
    "Matched EIA plant ID": "plant_id",
    "All to hydro": "all_to_hydro_m3",
    "Primary Purpose WaterConsumption": "gross_primary_m3",
    "Surface Area (acres)": "acres",
    "Evaporation Rate (mm/year)": "rate_mm",
    "NID All Purposes": "purposes",
    "NID Primary Purpose": "primary_purpose",
}


def count_purposes(text):
    """Number of comma-separated NID purposes. a dam with none listed counts as one."""
    return max(len([p for p in (x.strip() for x in text.split(",")) if p]), 1)


def check_gross_basis(dams):
    """Gross and net must share a basis: area x rate has to reproduce Siddik's 'All to hydro'."""
    recomputed = dams["acres"] * config.ACRE_M2 * dams["rate_mm"] / 1000.0
    ok = dams["all_to_hydro_m3"].notna() & recomputed.notna()
    reported = dams["all_to_hydro_m3"][ok]
    assert ((recomputed[ok] - reported).abs() / reported.abs().clip(lower=1.0)).max() <= 1e-9
    return dams


def load_siddik_dams():
    """One row per (dam, plant) with gross and net evaporation volumes (m3/yr)."""
    et_cf = pd.read_csv(config.DAM_ET_CF_CSV).pipe(lambda df: df.set_index(df["NIDID"].astype(str).str.strip())["et_cf_mm"])
    return (pd.read_csv(config.SIDDIK_DAMS_CSV)
            .rename(columns=SIDDIK_COLUMNS)
            .assign(nidid=lambda df: df["nidid"].astype(str).str.strip(),
                    plant_id=lambda df: pd.to_numeric(df["plant_id"], errors="coerce"),
                    all_to_hydro_m3=lambda df: pd.to_numeric(df["all_to_hydro_m3"], errors="coerce"),
                    gross_primary_m3=lambda df: pd.to_numeric(df["gross_primary_m3"], errors="coerce").fillna(0.0),
                    acres=lambda df: pd.to_numeric(df["acres"], errors="coerce"),
                    rate_mm=lambda df: pd.to_numeric(df["rate_mm"], errors="coerce"),
                    n_purposes=lambda df: df["purposes"].fillna("").astype(str).apply(count_purposes),
                    is_primary=lambda df: df["primary_purpose"].astype(str).str.strip().eq("Hydroelectric"))
            .pipe(check_gross_basis)
            .assign(et_cf_mm=lambda df: df["nidid"].map(et_cf).astype(float).fillna(0.0),
                    net_m3=lambda df: df["acres"] * config.ACRE_M2 * (df["rate_mm"] - df["et_cf_mm"]) / 1000.0)
            .assign(all_to_hydro_eqweight_m3=lambda df: df["all_to_hydro_m3"] / df["n_purposes"],
                    net_eqweight_m3=lambda df: df["net_m3"] / df["n_purposes"],
                    net_primary_m3=lambda df: df["net_m3"].where(df["is_primary"], 0.0))
            .dropna(subset=["plant_id", "all_to_hydro_m3"])
            .astype({"plant_id": int})
            [["nidid", "plant_id", "n_purposes", "et_cf_mm", *VOLUME_COLUMNS]])


def load_egrid_plant_subregion():
    """eGRID 2020 hydro plants with positive generation: plant_id, subregion, plngenan_mwh."""
    return (pd.read_excel(config.EGRID_2020_XLSX, sheet_name="PLNT20", header=1)
            .loc[lambda df: df["PLFUELCT"] == "HYDRO"]
            .assign(plant_id=lambda df: pd.to_numeric(df["ORISPL"], errors="coerce").astype("Int64"),
                    subregion=lambda df: df["SUBRGN"].astype(str).str.strip(),
                    plngenan_mwh=lambda df: pd.to_numeric(df["PLNGENAN"], errors="coerce"))
            .dropna(subset=["plant_id", "plngenan_mwh"])
            .loc[lambda df: df["plngenan_mwh"] > 0]
            .astype({"plant_id": int})
            [["plant_id", "subregion", "plngenan_mwh"]])


def aggregate_by_region(dams, plants):
    """Siddik-based factors per subregion (l/kWh)."""
    matched = (dams.merge(plants, on="plant_id", how="left")
               .loc[lambda df: df["subregion"].notna()])
    by_nidid = matched.groupby("nidid")
    gen_share = matched["plngenan_mwh"] / by_nidid["plngenan_mwh"].transform("sum")
    # A reservoir shared by several plants is counted once and split by generation share.
    return (matched
            .assign(**{col: by_nidid[col].transform("mean") * gen_share for col in VOLUME_COLUMNS})
            .groupby("subregion")
            .agg(**{c: (c, "sum") for c in VOLUME_COLUMNS}, plngenan_mwh=("plngenan_mwh", "sum"))
            .reset_index()
            .rename(columns={"subregion": "egrid_region"})
            .assign(**{col: lambda df, vol=vol: df[vol] / df["plngenan_mwh"] for vol, col in VOLUME_COLUMNS.items()})
            .assign(hydro_b2_fraction_ah=lambda df: B2_FRACTION * df["hydro_a_gross_all"],
                    hydro_b2_net_fraction_ah=lambda df: B2_FRACTION * df["hydro_a_net_all"])
            [["egrid_region", *VOLUME_COLUMNS.values(), "hydro_b2_fraction_ah", "hydro_b2_net_fraction_ah"]])


def load_peer_hydro():
    """Peer 2019 regional hydro factor (case C2), subregions only."""
    return (pd.read_csv(config.PEER_CSV)
            .rename(columns=str.strip)
            .assign(egrid_region=lambda df: df["egrid region"].astype(str).str.strip())
            .loc[lambda df: ~df["egrid_region"].isin(["", "nan", config.NATIONAL])]
            .assign(hydro_c2_net_primary=lambda df: pd.to_numeric(df["Hydro"]))
            [["egrid_region", "hydro_c2_net_primary"]])


def main():
    (load_peer_hydro()
     .merge(aggregate_by_region(load_siddik_dams(), load_egrid_plant_subregion()), on="egrid_region", how="left")
     .assign(hydro_d_zero=0.0)
     [["egrid_region", *config.CASE_COLUMNS.values()]]
     .sort_values("egrid_region")
     .reset_index(drop=True)
     .to_csv(config.HYDRO_FACTORS_CSV, index=False))


if __name__ == "__main__":
    main()
