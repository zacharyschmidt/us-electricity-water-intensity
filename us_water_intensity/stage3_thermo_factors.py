"""Stage 3: the per-year fuel factor table the intensity code reads.

    python -m us_water_intensity.stage3_thermo_factors
    -> data/water_factors_by_year.csv                  one row per (year 2010-2025, subregion), l/kWh
       data/water_type_shares_by_year.csv              thermal factor shares by cooling water type
       data/thermo_climate_multipliers.csv             rho per (cooling class, subregion)
       data/eia_thermo_factors_fuel_cooling_by_year.csv national factor per (fuel, cooling class, year)

Needs the EIA-860/-923 archives in data/external/ (gitignored), downloaded by
`python -m us_water_intensity.fetch_eia`.

Columns of water_factors_by_year.csv (same layout as data/peer_water_factors_egrid.csv):
- Coal, Gas, Oil, Nuclear, Biomass: cooling water only factors from us_water_intensity/cooling_factors.py.
  Uses the subregion's value where it has plants of that fuel, otherwise the national value.
  Peer's upstream fuel-cycle water is deliberately not included.
- Other fossil = Oil, Other unknown/purchased = Gas.
- Hydro, Geothermal: Peer et al. (2019) subregional values, unchanged
  (stage 5 replaces Hydro for each evaporation accounting case).
- Wind, Solar: Peer et al. (2019) national value (0.011 l/kWh) in every subregion
  and year. Peer's subregional values are all 0.011 except for 0s in regions
  that had no wind or solar plants in 2014. Some of those regions have added wind and solar after 2014,
  so the 0s probably understate water use. Peer tabulates this water as upstream, but
  its source (Grubert & Sanders 2018) describes it as operational washing, so we
  keep it inside the boundary.
"""

import numpy as np
import pandas as pd

from us_water_intensity import common, config
from us_water_intensity import cooling_factors as cf
from us_water_intensity import eia_cooling_loaders as eia

OUTPUTS = [config.THERMO_MULTIPLIERS_CSV, config.THERMO_FUEL_COOLING_CSV,
           config.WATER_FACTORS_CSV, config.WATER_TYPE_SHARES_CSV]

YEARS = range(2010, 2026)
WIND_SOLAR_FACTOR = 0.011  # l/kWh, Peer et al. (2019) SM Table 15, National row


def factor_table(peer, year, regional, national):
    """Peer's table used as a template. We replace the thermal fuels our calculated 
    plant cooling water factors: the subregion's own where it has plants of that fuel, 
    otherwise the national one. Other fossil and Other unknown/purchased use Oil and Gas factors, 
    and Wind and Solar are set to Peer's national value"""
    by_fuel = regional.set_index(["fuel", "egrid_subregion"])["cons_lpkwh"]
    return (peer.assign(year=year)
            .assign(**{f: lambda df, f=f: df["egrid region"].map(by_fuel[f]).fillna(national[f])
                       for f in cf.THERMO_FUELS})
            .assign(**{alias: lambda df, src=src: df[src] for alias, src in config.THERMAL_ALIASES.items()},
                    Wind=WIND_SOLAR_FACTOR, Solar=WIND_SOLAR_FACTOR)
            [["year", *peer.columns]])


def share_table(peer, year, shares):
    """Water-type shares for every Peer-table region and thermal column. A region without
    plants of a certain fuel gets the National share, since it uses the national factor."""
    nat = shares.loc[lambda df: df["egrid_subregion"] == config.NATIONAL].set_index("fuel")[config.WATER_TYPES]
    reg = shares.set_index(["fuel", "egrid_subregion"])[config.WATER_TYPES]
    cells = pd.MultiIndex.from_product([peer["egrid region"], config.THERMAL_FUELS], names=["egrid region", "fuel"])
    source_fuel = cells.get_level_values("fuel").map(lambda f: config.THERMAL_ALIASES.get(f, f))
    lookup = pd.MultiIndex.from_arrays([source_fuel, cells.get_level_values("egrid region")])
    present = np.broadcast_to(lookup.isin(reg.index)[:, None], (len(cells), len(config.WATER_TYPES)))
    return (reg.reindex(lookup).set_axis(cells)
            .where(present, nat.reindex(source_fuel).set_axis(cells))
            .reset_index()
            .assign(year=year)
            [["year", "egrid region", "fuel", *config.WATER_TYPES]])


def main():
    peer = common.read_table(config.PEER_CSV)
    feats = cf.panel_features(eia.load_panel())
    plants = {year: cf.build_plant_year(year, feats) for year in YEARS}
    # rho pools every year, so it is fitted before the per-year tables.
    rho = cf.regional_climate_multipliers(pd.concat(plants.values(), ignore_index=True))

    fuel_cooling, factors, shares = [], [], []
    for year, plant in plants.items():
        nat_fc = cf.national_fuel_cooling_factors(plant)
        nat_f = cf.national_fuel_factors(plant)
        fuel_cooling.append(nat_fc)
        factors.append(factor_table(peer, year, cf.regional_factor_table(plant, nat_fc, nat_f, rho),
                                    nat_f.set_index("fuel")["cons_lpkwh"]))
        shares.append(share_table(peer, year, cf.water_type_shares(plant, nat_fc, nat_f, rho)))

    rho.to_csv(config.THERMO_MULTIPLIERS_CSV, index=False)
    pd.concat(fuel_cooling, ignore_index=True).to_csv(config.THERMO_FUEL_COOLING_CSV, index=False)
    pd.concat(factors, ignore_index=True).to_csv(config.WATER_FACTORS_CSV, index=False)
    pd.concat(shares, ignore_index=True).to_csv(config.WATER_TYPE_SHARES_CSV, index=False)


if __name__ == "__main__":
    main()
