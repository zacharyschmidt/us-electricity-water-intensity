"""Thermal power generation cooling-water factors per fuel, cooling class, subregion and year (stage 3).

For each year 2010-2025, from EIA-923 schedule 8D (monthly cooling water per plant)
and Page 1 (monthly net generation), with EIA-860 capacity and cooling codes:

1. Plausibility filter per plant-month (Sjostedt et al. 2025, adapted):
       gamma = (net generation / summer capacity) / cooling hours
   keep 0.1 <= gamma <= 1.1 and net generation > 0. The ceiling is 1.1, not 1.0,
   because nuclear units run a few percent above their summer rating. Then drop
   months whose implied consumption exceeds 8 l/kWh or withdrawal 700 l/kWh
   (volume reporting errors).
2. Zero/blank screen. A kept month that reports zero or blank consumption is
   suspect if either
     A (physics): the plant is not dry-cooled and the row is wholly unreported,
       or it is once-through with no withdrawal, or it is recirculating; or
     B (history): over 2014-2025 the plant's median positive intensity is
       >= 0.1 l/kWh and it reports positive consumption in >= 25% of its months.
   Suspect months are filled: recirculating systems that report withdrawal and
   discharge get clip(withdrawal - discharge, 0), capped at 8 l/kWh. The rest get
   that year's generation-weighted median intensity of their (fuel, cooling class)
   among positive months (per-fuel median if the cell has < 5 months).
3. National factor per (fuel, cooling class) = sum consumption / sum generation of
   the kept plants, in l/kWh. Subregional factor per fuel = generation mix over
   cooling classes x those national factors.
4. Regional multiplier rho per (cooling class, subregion): observed over expected
   consumption across all years, shrunk toward 1 with a per-class kappa (empirical
   Bayes), applied to recirculating and pond systems and renormalized per (fuel,
   class, year) so national factors do not change. It corrects observed intensity;
   it is not a validated climate effect.
5. Water-type shares: each factor is split by cooling water type (fresh, reclaimed,
   brackish, saline, unknown) with the same weights.
"""

import numpy as np
import pandas as pd

from us_water_intensity import config
from us_water_intensity import eia_cooling_loaders as eia

MGAL_MWH_TO_LPKWH = 3785.41      # million gallons per MWh -> liters per kWh
GAMMA_LOW, GAMMA_HIGH = 0.1, 1.1
CONS_MAX_LPKWH = 8.0
WDR_MAX_LPKWH = 700.0
THERMO_FUELS = ["Coal", "Oil", "Gas", "Nuclear", "Biomass"]


def lpkwh(volume_mgal, netgen_mwh):
    """Intensity in l/kWh from a volume in million gallons and generation in MWh."""
    return volume_mgal / netgen_mwh * MGAL_MWH_TO_LPKWH


# --- 1. Plausibility filter -------------------------------------------------------------

def kept_plant_months(year):
    """-> (kept plant-months, plant-month cooling frame, plant -> fuel)."""
    gen_pm, fuel = eia.load_generation(year)
    cool = eia.load_cooling(year)
    kept = (gen_pm.merge(cool, on=["plant_id", "month"], how="inner")
            .merge(eia.load_capacity(year), on="plant_id", how="left")
            .assign(gamma=lambda df: df["netgen"] / df["summer_cap_mw"].replace(0, np.nan)
                    / df["cool_hours"].replace(0, np.nan))
            .loc[lambda df: df["gamma"].between(GAMMA_LOW, GAMMA_HIGH, inclusive="both") & (df["netgen"] > 0)]
            .loc[lambda df: (lpkwh(df["cons_mgal"], df["netgen"]).fillna(0) <= CONS_MAX_LPKWH)
                 & (lpkwh(df["wdr_mgal"], df["netgen"]).fillna(0) <= WDR_MAX_LPKWH)])
    return kept, cool, fuel


# --- 2. Zero/blank screen -----------------------------------------------------------------

def panel_features(panel):
    """Per plant over 2014-2025: months with generation, share positive, median positive intensity."""
    panel = panel.assign(pos=lambda df: df["cons_status"] == "positive",
                         int_lpkwh=lambda df: lpkwh(df["cons_mgal"], df["netgen"]))
    return (panel.groupby("plant_id").agg(n_gen=("pos", "size"), n_pos=("pos", "sum"))
            .assign(share_pos=lambda df: df["n_pos"] / df["n_gen"],
                    median_pos=panel.loc[panel["pos"]].groupby("plant_id")["int_lpkwh"].median()))


def suspect_mask(records, feats):
    """Rule A or rule B of the zero/blank screen, for zero/blank records."""
    cc = records["cool_class"]
    pure_nonreport = (records["cons_status"] == "blank") & records["wdr_all_blank"] & records["dis_all_blank"]
    a = (cc != "dry") & (pure_nonreport | ((cc == "once_through") & ~(records["wdr_mgal"] > 0)) | (cc == "recirc"))
    f = feats.reindex(records["plant_id"])
    b = ((f["n_gen"] > 0) & (f["median_pos"] >= 0.1) & (f["share_pos"] >= 0.25)).to_numpy()
    return a | b


def weighted_median(values, weights):
    """Left weighted median (first value whose cumulative weight reaches half)."""
    order = np.argsort(values)
    v, w = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float("nan")
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def class_benchmarks(positives):
    """Generation-weighted median positive intensity per (fuel, class) and per fuel, cells of >= 5 months."""
    positives = positives.assign(intensity=lambda df: lpkwh(df["cons_mgal"], df["netgen"]))

    def medians(keys):
        return pd.Series({k: weighted_median(g["intensity"].to_numpy(), g["netgen"].to_numpy())
                          for k, g in positives.groupby(keys) if len(g) >= 5}, dtype=float)

    return medians(["fuel", "cool_class"]), medians("fuel")


def fill_zero_blank(pm, fuel_map, feats):
    """Fill suspect zero/blank consumption. Adds `own_signal`: False for months whose
    consumption is a national benchmark (or a suspect left unfilled)."""
    fuel_of = fuel_map.drop_duplicates("plant_id").set_index("plant_id")["fuel"]
    uni = (pm.assign(fuel=lambda df: df["plant_id"].map(fuel_of))
           .loc[lambda df: (df["netgen"] > 0) & df["fuel"].isin(THERMO_FUELS) & df["cool_class"].notna()])
    records = uni.loc[uni["cons_status"].isin(["zero", "blank"])]
    sus = records.loc[suspect_mask(records, feats)]
    bench_cell, bench_fuel = class_benchmarks(uni.loc[uni["cons_status"] == "positive"])

    # Recirculating months that report withdrawal and discharge carry their own signal.
    own = ~sus["wdr_all_blank"] & ~sus["dis_all_blank"] & (sus["cool_class"] == "recirc")
    cap = CONS_MAX_LPKWH * sus["netgen"] / MGAL_MWH_TO_LPKWH
    from_own = np.minimum(np.maximum(sus["wdr_mgal"] - sus["dis_mgal"], 0.0), cap)
    cell = pd.Series(bench_cell.reindex(pd.MultiIndex.from_frame(sus[["fuel", "cool_class"]])).to_numpy(), index=sus.index)
    bench = cell.where(cell.notna(), pd.Series(bench_fuel.reindex(sus["fuel"]).to_numpy(), index=sus.index))
    from_bench = bench * sus["netgen"] / MGAL_MWH_TO_LPKWH

    fill = from_own.where(own, from_bench)
    filled = pm.index.isin(fill.index[own | bench.notna()])
    return pm.assign(cons_mgal=lambda df: df["cons_mgal"].where(~filled, fill.reindex(df.index)),
                     own_signal=lambda df: ~df.index.isin(sus.index[~own]))


# --- Plant-year table ------------------------------------------------------------------------

def fractions(w, *fallbacks, keys):
    """Within-group fractions of the first weight with a positive group total."""
    out = pd.Series(np.nan, index=w.index)
    for cand in (w, *fallbacks):
        cand = cand.fillna(0).clip(lower=0)
        tot = cand.groupby(keys).transform("sum")
        out = out.where(out.notna(), (cand / tot).where(tot > 0))
    return out


def split_by_water_type(kept, wt):
    """Split each kept plant-month's volumes over water type x source in proportion to
    its raw 8D volumes (consumption, else withdrawal, else row count). months absent
    from the 8D codes go to "unknown"."""
    keys = ["plant_id", "month"]
    k = kept[keys + ["cons_mgal", "wdr_mgal"]]
    m = wt.merge(k[keys], on=keys, how="inner")
    gid = [m["plant_id"], m["month"]]
    m = (m.assign(f_cons=fractions(m["cons_mgal"], m["wdr_mgal"], m["n_rows"].astype(float), keys=gid),
                  f_wdr=fractions(m["wdr_mgal"], m["cons_mgal"], m["n_rows"].astype(float), keys=gid))
         .drop(columns=["cons_mgal", "wdr_mgal"])
         .merge(k, on=keys, how="left")
         .assign(cons_mgal=lambda df: df["cons_mgal"] * df["f_cons"],
                 wdr_mgal=lambda df: df["wdr_mgal"] * df["f_wdr"]))
    miss = (k.merge(wt[keys].drop_duplicates(), on=keys, how="left", indicator=True)
            .loc[lambda df: df["_merge"] == "left_only"]
            .drop(columns="_merge")
            .assign(water_type="unknown", water_source="unknown", water_type_attr="none"))
    cols = keys + ["water_type", "water_source", "water_type_attr", "cons_mgal", "wdr_mgal"]
    return pd.concat([m[cols], miss.reindex(columns=cols)], ignore_index=True)


def build_plant_year(year, feats):
    """One row per thermoelectric plant: kept-month consumption, withdrawal, generation,
    the same restricted to own-signal months (for rho), fuel, tech, cooling class,
    subregion, and consumption/withdrawal by water type."""
    kept, cool, fuel = kept_plant_months(year)
    kept = (fill_zero_blank(kept, fuel, feats)
            .assign(cons_obs=lambda df: df["cons_mgal"].where(df["own_signal"], 0.0),
                    netgen_obs=lambda df: df["netgen"].where(df["own_signal"], 0.0)))
    gas_tech = eia.load_gas_tech(year).set_index("plant_id")["gas_tech"]
    plant = (kept.groupby("plant_id")
             .agg(cons_mgal=("cons_mgal", "sum"), wdr_mgal=("wdr_mgal", "sum"), netgen_mwh=("netgen", "sum"),
                  cons_obs_mgal=("cons_obs", "sum"), netgen_obs_mwh=("netgen_obs", "sum"))
             .reset_index()
             .merge(fuel, on="plant_id", how="left")
             .merge(cool[["plant_id", "cool_class"]].drop_duplicates("plant_id"), on="plant_id", how="left")
             .merge(eia.load_plant_subregion(year), on="plant_id", how="left")
             .assign(year=year,
                     tech=lambda df: df["fuel"].where(df["fuel"] != "Gas", df["plant_id"].map(gas_tech).fillna("Gas")))
             .loc[lambda df: df["fuel"].isin(THERMO_FUELS) & (df["netgen_mwh"] > 0) & df["cool_class"].notna()]
             .reset_index(drop=True))

    pairs = [(v, q) for q in config.WATER_TYPES for v in ("cons", "wdr")]
    by_type = (split_by_water_type(kept, eia.load_cooling_water_types(year))
               .loc[lambda df: df["plant_id"].isin(plant["plant_id"])]
               .groupby(["plant_id", "water_type", "water_source", "water_type_attr"], as_index=False)
               [["cons_mgal", "wdr_mgal"]].sum()
               .pivot_table(index="plant_id", columns="water_type", values=["cons_mgal", "wdr_mgal"], aggfunc="sum")
               .reindex(columns=pd.MultiIndex.from_tuples([(f"{v}_mgal", q) for v, q in pairs])))
    return plant.assign(**{f"{v}_{q}_mgal": plant["plant_id"].map(by_type[(f"{v}_mgal", q)]).fillna(0.0)
                           for v, q in pairs})


# --- 3. National factors ---------------------------------------------------------------------

def pooled_row(g):
    """Pooled consumption and withdrawal intensity (l/kWh) of a group of plants: sum volume / sum generation."""
    denom = g["netgen_mwh"].sum()
    return {"year": g["year"].iloc[0], "n_plants": len(g), "gen_mwh": denom,
            "cons_lpkwh": float(lpkwh(g["cons_mgal"].sum(), denom)) if denom > 0 else np.nan,
            "wdr_lpkwh": float(lpkwh(g["wdr_mgal"].sum(), denom)) if denom > 0 else np.nan}


def national_fuel_cooling_factors(plant):
    return pd.DataFrame([{"fuel": fuel, "cool_class": cc, **pooled_row(g)}
                         for (fuel, cc), g in plant.groupby(["fuel", "cool_class"])]
                        )[["year", "fuel", "cool_class", "n_plants", "gen_mwh", "cons_lpkwh", "wdr_lpkwh"]]


def national_fuel_factors(plant):
    return pd.DataFrame([{"fuel": fuel, **pooled_row(g)} for fuel, g in plant.groupby("fuel")]
                        )[["year", "fuel", "n_plants", "cons_lpkwh", "wdr_lpkwh"]]


# --- 4. Regional multiplier --------------------------------------------------------------------

def shrinkage_kappa(cells):
    """kappa = sigma^2 within cells / tau^2 between cells (method of moments) for plant
    log ratios `r` grouped by `cell`. cells with < 2 plants are left out, inf if tau^2 <= 0."""
    n = cells.groupby("cell")["r"].size()
    keep = n[n >= 2].index
    if len(keep) < 2:
        return float("inf")
    sub = cells[cells["cell"].isin(keep)]
    g = sub.groupby("cell")["r"]
    n, m = g.size(), g.mean()
    sigma2 = ((sub["r"] - sub["cell"].map(m)) ** 2).sum() / (n - 1).sum()
    tau2 = m.var(ddof=1) - (sigma2 / n).mean()
    return float(sigma2 / tau2) if tau2 > 0 else float("inf")


def regional_climate_multipliers(plants):
    """rho per (cooling class, subregion) from all plant-years pooled.

    Expected water = own-signal generation x the national own-signal intensity of the
    plant's (year, tech, class) cell. rho_raw = observed / expected over the cell's
    plant-years. rho = (n rho_raw + kappa) / (n + kappa) with n distinct plants.
    Only recirculating and pond systems get a multiplier, and only with five or more
    plants; everything else keeps rho = 1.
    """
    cell = ["year", "tech", "cool_class"]
    keys = ["cool_class", "egrid_subregion"]
    p = (plants.loc[lambda df: df["cool_class"].isin(["recirc", "pond"])]
         .assign(exp_obs_mgal=lambda df: df["netgen_obs_mwh"]
                 * (df.groupby(cell)["cons_obs_mgal"].transform("sum") / df.groupby(cell)["netgen_obs_mwh"].transform("sum")))
         .loc[lambda df: df["egrid_subregion"].notna() & (df["exp_obs_mgal"] > 0)])
    by_plant = (p.groupby(keys + ["plant_id"], as_index=False)
                .agg(cons=("cons_obs_mgal", "sum"), exp=("exp_obs_mgal", "sum")))
    kappa = {cc: shrinkage_kappa(pd.DataFrame({"cell": g["egrid_subregion"].to_numpy(),
                                               "r": np.log(g["cons"] / g["exp"]).to_numpy()}))
             for cc, g in by_plant.loc[by_plant["cons"] > 0].groupby("cool_class")}
    out = (p.groupby(keys).agg(gen_mwh=("netgen_mwh", "sum"), cons=("cons_obs_mgal", "sum"), exp=("exp_obs_mgal", "sum"))
           .join(by_plant.groupby(keys).size().rename("n_plants"))
           .reset_index()
           .assign(rho_raw=lambda df: df["cons"] / df["exp"],
                   kappa=lambda df: df["cool_class"].map(kappa).fillna(float("inf"))))
    n, k = out["n_plants"].astype(float), out["kappa"]
    w = np.where(np.isinf(k), 0.0, n / (n + k.replace(np.inf, 0.0)))
    return (out.assign(rho=lambda df: (w * df["rho_raw"] + (1.0 - w)).where(df["n_plants"] >= 5, 1.0))
            [["cool_class", "egrid_subregion", "n_plants", "gen_mwh", "rho_raw", "kappa", "rho"]])


def regional_cells(plant, nat_fc, nat_f, rho):
    """(fuel, subregion, class) cells: generation mix, effective factor natfac
    (national factor x rho renormalized per fuel and class) and contrib = mix x natfac."""
    natfc = nat_fc.set_index(["fuel", "cool_class"])["cons_lpkwh"]
    natf = nat_f.set_index("fuel")["cons_lpkwh"]
    rmap = rho.set_index(["cool_class", "egrid_subregion"])["rho"]
    gen = (plant.dropna(subset=["egrid_subregion"])
           .groupby(["fuel", "egrid_subregion", "cool_class"], as_index=False)["netgen_mwh"].sum()
           .assign(fs_gen=lambda df: df.groupby(["fuel", "egrid_subregion"])["netgen_mwh"].transform("sum"))
           .assign(mix=lambda df: df["netgen_mwh"] / df["fs_gen"],
                   natfac=lambda df: pd.Series(natfc.reindex(pd.MultiIndex.from_frame(df[["fuel", "cool_class"]])).to_numpy(),
                                               index=df.index)
                   .where(lambda s: s.notna(), natf.reindex(df["fuel"]).to_numpy()),
                   rho=lambda df: rmap.reindex(pd.MultiIndex.from_frame(df[["cool_class", "egrid_subregion"]]))
                   .fillna(1.0).to_numpy()))
    # Renormalize rho within each (fuel, class) so the national factor is unchanged.
    wsum = (gen["netgen_mwh"] * gen["rho"]).groupby([gen["fuel"], gen["cool_class"]]).transform("sum")
    gsum = gen.groupby(["fuel", "cool_class"])["netgen_mwh"].transform("sum")
    return (gen.assign(natfac=gen["natfac"] * gen["rho"] / (wsum / gsum))
            .assign(contrib=lambda df: df["mix"] * df["natfac"]))


def regional_factor_table(plant, nat_fc, nat_f, rho):
    """[fuel, egrid_subregion, cons_lpkwh] = sum over classes of contrib"""
    return (regional_cells(plant, nat_fc, nat_f, rho)
            .groupby(["fuel", "egrid_subregion"], as_index=False)["contrib"].sum()
            .rename(columns={"contrib": "cons_lpkwh"}))


# --- 5. Water-type shares ------------------------------------------------------------------------

def type_shares(g):
    """Consumption-weighted water-type shares of a group of plants (withdrawal if no consumption)."""
    for v in ("cons", "wdr"):
        tot = g[f"{v}_mgal"].sum()
        if tot > 0:
            return pd.Series({q: g[f"{v}_{q}_mgal"].sum() / tot for q in config.WATER_TYPES})
    return pd.Series({q: np.nan for q in config.WATER_TYPES})


def type_share_table(plant, keys):
    """Water-type shares per group of plants: one row per group, one column per water type."""
    return plant.groupby(keys).apply(type_shares, include_groups=False)


def water_type_shares(plant, nat_fc, nat_f, rho):
    """[year, fuel, egrid_subregion, <water types>]: each cell's share (falling back to the
    national class share, then the national fuel share), combined with the factor
    weights so factor x share is exactly that type's part. Plus one National row per fuel."""
    year = int(plant["year"].iloc[0])
    nat_cell = type_share_table(plant, ["fuel", "cool_class"])
    nat_fuel = type_share_table(plant, "fuel")
    reg_cell = type_share_table(plant.dropna(subset=["egrid_subregion"]), ["fuel", "cool_class", "egrid_subregion"])

    def cell_share(f, c, s):
        for table, key in ((reg_cell, (f, c, s)), (nat_cell, (f, c)), (nat_fuel, f)):
            if key in table.index and table.loc[key].notna().all():
                return table.loc[key]
        return pd.Series({q: float(q == "unknown") for q in config.WATER_TYPES})

    rows = []
    for (f, s), g in regional_cells(plant, nat_fc, nat_f, rho).groupby(["fuel", "egrid_subregion"]):
        w = np.nan_to_num(g["contrib"].to_numpy())
        sh = np.array([cell_share(f, c, s).to_numpy() for c in g["cool_class"]])
        vec = (w @ sh) / w.sum() if w.sum() > 0 else cell_share(f, None, None).to_numpy()
        rows.append({"year": year, "fuel": f, "egrid_subregion": s, **dict(zip(config.WATER_TYPES, vec))})
    for f in nat_fuel.index:
        rows.append({"year": year, "fuel": f, "egrid_subregion": config.NATIONAL, **cell_share(f, None, None).to_dict()})
    return pd.DataFrame(rows, columns=["year", "fuel", "egrid_subregion", *config.WATER_TYPES])
