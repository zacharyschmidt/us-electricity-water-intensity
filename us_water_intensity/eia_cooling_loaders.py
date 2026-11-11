"""Readers for the EIA-860 / EIA-923 files behind the thermal plantcooling factors (stage 3).

The archives live in data/external/eia860 and data/external/eia923
downloaded by `python -m us_water_intensity.fetch_eia`). these are slow to read, 
so each per-year loader below is wrapped in `cached`, which pickles its
result to data/external/eia_cache/<name>_<year>.pkl on first use. Delete that
folder after changing a loader. The small code tables read many times per build
are memoised in memory with lru_cache instead.

File layouts changed across years (see LAYOUT):
- 2010-2011 8D reports water as rates in cubic feet per second, not volumes:
  monthly volume = rate x hours in service x CFS_HOUR_TO_MGAL.
- 2012 has the modern sheet but its "(gallons per minute)" rates are really cfs
- 8D has no usable cooling-type column before 2013. 2010-2012 take the type from
  the EIA-860 EnviroEquip "Cooling" sheet, and 2013 backfills from it.
- Header rows are found by scanning, because they shift between release years.
- 2008-2009 8D is annual-only and not used. earlier years clamp to 2010.
"""

import functools
import pickle
import re
import zipfile

import numpy as np
import pandas as pd

from us_water_intensity import common, config

# One cfs flowing for one hour, in million gallons (3600 s x 7.48052 gal/ft3 / 1e6).
CFS_HOUR_TO_MGAL = 3600.0 * 7.48052 / 1e6

# --- Per-year file layout --------------------------------------------------------
# cool_format: "volume" = "* Volume (million gallons)" columns; "rate_cfs" = cfs rates.
# type_source: "8d" = 8D "Type of Cooling System"; "860" = EnviroEquip join; "8d+860" = both.
MODERN_LAYOUT = {
    "gen_member": r"Schedules[ _]2_3",
    "cap_member": r"3_1_Generator", "cap_sheet": "Operable", "cap_header": "Summer Capacity",
    "cool_member": r"Schedule_8", "cool_sheet": "8D Cooling System Information",
    "cool_header": "Type of Cooling", "cool_format": "volume", "type_source": "8d",
    "envequip_member": None, "envequip_sheet": None,
}
LAYOUT_OVERRIDES = {
    2010: {"cap_member": r"GeneratorsY2010", "cap_sheet": "Exist", "cap_header": "SUMMER_CAPABILITY",
           "cool_member": r"SCHEDULE 3A", "cool_sheet": "Cooling Operations",
           "cool_header": "Hours in Service", "cool_format": "rate_cfs", "type_source": "860",
           "envequip_member": r"EnviroEquipY2010", "envequip_sheet": "Cooling"},
    2011: {"cap_member": r"GeneratorY2011", "cap_sheet": "operable", "cap_header": "SUMMER_CAPABILITY",
           "cool_member": r"Schedule_8", "cool_sheet": "8D Cooling Operations",
           "cool_header": "Hours in Service", "cool_format": "rate_cfs", "type_source": "860",
           "envequip_member": r"EnviroEquip\.xlsx", "envequip_sheet": "cooling"},
    2012: {"cap_member": r"GeneratorY2012", "cap_sheet": "Operable",
           "cool_format": "rate_cfs", "type_source": "860",
           "envequip_member": r"EnviroEquipY2012", "envequip_sheet": "Cooling"},
    2013: {"type_source": "8d+860",
           "envequip_member": r"6_2_EnviroEquip_Y2013", "envequip_sheet": "Cooling"},
}


def layout(year):
    return {**MODERN_LAYOUT, **LAYOUT_OVERRIDES.get(year, {})}


# --- Code tables -----------------------------------------------------------------------
# EIA energy-source codes -> fuel. Codes not listed (hydro, wind, solar, geothermal,
# storage, etc.) are not thermal generation and do not vote for a plant's fuel.
FUEL_CODE_MAP = {
    "ANT": "Coal", "BIT": "Coal", "LIG": "Coal", "SUB": "Coal", "RC": "Coal",
    "SGC": "Coal", "WC": "Coal", "CBL": "Coal", "PC": "Coal", "COL": "Coal",
    "NG": "Gas", "BFG": "Gas", "OG": "Gas", "PG": "Gas", "SGP": "Gas", "OOG": "Gas",
    "DFO": "Oil", "RFO": "Oil", "JF": "Oil", "KER": "Oil", "WO": "Oil", "RG": "Oil", "PEL": "Oil",
    "NUC": "Nuclear",
    "WDS": "Biomass", "WDL": "Biomass", "BLQ": "Biomass", "OBG": "Biomass",
    "OBL": "Biomass", "OBS": "Biomass", "MSB": "Biomass", "MSN": "Biomass",
    "SLW": "Biomass", "TDF": "Biomass", "AB": "Biomass", "LFG": "Biomass",
    "WWW": "Biomass", "WOO": "Biomass", "WOC": "Biomass", "MLG": "Biomass",
    "OBW": "Biomass", "DG": "Biomass", "ORW": "Biomass",
}
# Combined-cycle prime movers. with ST these are the cooled gas prime movers.
CC_PRIME_MOVERS = {"CA", "CT", "CS"}

MONTH_BY_ABBR = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

# EIA-860 COOLING_TYPE codes -> class. OF/OS are pre-2012 once-through codes
# once-through with a pond stays once-through. HR* hybrids count as recirc.
COOLING_CODE_MAP = {
    "ON": "once_through", "OC": "once_through", "OF": "once_through", "OS": "once_through",
    "RF": "recirc", "RI": "recirc", "RN": "recirc", "RC": "pond", "DC": "dry",
}

# EIA-860 water type codes. BE (treated effluent) counts as reclaimed and OT (other) as
# unknown. blank codes take the fallbacks in attribute_water_codes.
WATER_TYPE_CODE_MAP = {"FR": "fresh", "BE": "reclaimed", "BR": "brackish", "SA": "saline", "OT": "unknown"}
WATER_SOURCE_CODE_MAP = {"SW": "surface", "GW": "groundwater", "PD": "plant_discharge", "OT": "other"}
# years whose EnviroEquip Cooling sheet has water codes (2010 takes 2011's)
WATER_CODE_YEARS = range(2011, 2026)


def normalize_cooling_type(value):
    """EIA-923 'Type of Cooling System' text -> once_through / pond / recirc / dry / None."""
    s = str(value).lower()
    if "once through" in s or "once-through" in s:
        return "once_through"
    if "pond" in s:
        return "pond"
    if "hybrid" in s:
        return "recirc"
    if "dry" in s:
        return "dry"
    if "recirculating" in s:
        return "recirc"
    return None


def normalize_cooling_code(value):
    c = str(value).strip().upper()
    if c in COOLING_CODE_MAP:
        return COOLING_CODE_MAP[c]
    if c.startswith("HR"):
        return "recirc"
    return None


def normalize_water_type(value):
    return WATER_TYPE_CODE_MAP.get(str(value).strip().upper())


def normalize_water_source(value):
    return WATER_SOURCE_CODE_MAP.get(str(value).strip().upper())


# --- File access -----------------------------------------------------------------------

def cached(name):
    """Pickle a per-year loader's result to EIA_CACHE/<name>_<year>.pkl."""
    def wrap(fn):
        @functools.wraps(fn)
        def load(year):
            path = config.EIA_CACHE / f"{name}_{year}.pkl"
            if path.exists():
                return pickle.loads(path.read_bytes())
            value = fn(year)
            config.EIA_CACHE.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(value))
            return value
        return load
    return wrap


def eia860_zip(year):
    return config.EIA860_DIR / f"eia860{year}.zip"


def eia923_zip(year):
    return config.EIA923_DIR / f"f923_{year}.zip"


def read_zip_excel(zip_path, member_pat, sheet, header_token, max_scan=10):
    """Read `sheet` from the first zip member matching `member_pat`.

    The header row is the first of the top `max_scan` rows containing
    `header_token` (underscore-insensitive). Header whitespace is collapsed.
    """
    zf = zipfile.ZipFile(zip_path)
    member = next(n for n in zf.namelist() if re.search(member_pat, n, re.IGNORECASE))
    raw = pd.read_excel(zf.open(member), sheet_name=sheet, header=None, nrows=max_scan)
    tok = header_token.lower().replace("_", " ")
    hdr = next(i for i in range(len(raw))
               if any(tok in str(v).lower().replace("_", " ") for v in raw.iloc[i].to_numpy()))
    return (pd.read_excel(zf.open(member), sheet_name=sheet, header=hdr)
            .rename(columns=lambda c: re.sub(r"\s+", " ", str(c)).strip()))


def col(df, *needles):
    """The first column whose name contains all of the strings in `needles` (case-insensitive)."""
    return next(c for c in df.columns if all(n.lower() in c.lower() for n in needles))


def norm_cooling_id(s):
    """Cooling-system id as a join key ('1.0' and '1' both become '1')."""
    return s.astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)


def netgen_month_columns(df):
    """'Netgen January' (2014+), 'Netgen_Jan' (2011), 'NETGEN_JAN' (2010)."""
    return [c for c in df.columns
            if (m := re.match(r"(?i)netgen[\s_]+(\w+)$", c)) and m.group(1)[:3].lower() in MONTH_BY_ABBR]


# --- EIA-860 ---------------------------------------------------------------------------

def load_cooling_types_860(year):
    """EnviroEquip 'Cooling' -> [plant_id, cooling_id, cool_class_860] (first code that maps)."""
    lay = layout(year)
    df = read_zip_excel(eia860_zip(year), lay["envequip_member"], lay["envequip_sheet"], "Cooling Type")
    type_cols = [c for c in df.columns if re.match(r"(?i)cooling[ _]?type", c)]
    return (df.pipe(common.coerce_plant_id, col(df, "Plant", "Code"))
            .assign(cooling_id=lambda d: norm_cooling_id(d[col(d, "Cooling", "ID")]),
                    cool_class_860=lambda d: d[type_cols].map(normalize_cooling_code).bfill(axis=1).iloc[:, 0])
            .dropna(subset=["cool_class_860"])
            [["plant_id", "cooling_id", "cool_class_860"]]
            .drop_duplicates(["plant_id", "cooling_id"]))


@functools.cache
def load_water_codes_860(year):
    """EnviroEquip 'Cooling' -> [plant_id, cooling_id, water_type, water_source] (None if blank)."""
    lay = layout(year)
    df = read_zip_excel(eia860_zip(year), lay["envequip_member"] or r"6_2_EnviroEquip",
                        lay["envequip_sheet"] or "Cooling", "Water Type Code")
    return (df.pipe(common.coerce_plant_id, col(df, "Plant", "Code"))
            .assign(cooling_id=lambda d: norm_cooling_id(d[col(d, "Cooling", "ID")]),
                    water_type=lambda d: d[col(d, "Water", "Type", "Code")].map(normalize_water_type),
                    water_source=lambda d: d[col(d, "Water", "Source", "Code")].map(normalize_water_source))
            [["plant_id", "cooling_id", "water_type", "water_source"]]
            .reset_index(drop=True)
            .drop_duplicates(["plant_id", "cooling_id"]))


@cached("cap")
def load_capacity(year):
    """Generator table -> [plant_id, summer_cap_mw] summed over the plant's generators."""
    lay = layout(year)
    df = read_zip_excel(eia860_zip(year), lay["cap_member"], lay["cap_sheet"], lay["cap_header"])
    cap = col(df, "Summer", "Cap")
    return (df.assign(summer_cap_mw=lambda d: pd.to_numeric(d[cap], errors="coerce"))
            .pipe(common.coerce_plant_id, col(df, "Plant", "Code"))
            .groupby("plant_id", as_index=False)["summer_cap_mw"].sum())


# --- EIA-923 Page 1 (generation) ---------------------------------------------------------

@functools.lru_cache(maxsize=2)
def read_page1(year):
    """Page 1 with an integer plant_id and numeric monthly net generation.

    Returns (df, fuel code column, month columns); generation and gas tech both read it.
    """
    df = read_zip_excel(eia923_zip(year), layout(year)["gen_member"],
                        "Page 1 Generation and Fuel Data", "Plant Id")
    month_cols = netgen_month_columns(df)
    df = (df.assign(**{c: lambda d, c=c: pd.to_numeric(d[c], errors="coerce") for c in month_cols})
          .pipe(common.coerce_plant_id, col(df, "Plant Id")))
    return df, col(df, "Reported", "Fuel Type Code"), month_cols


@cached("gen")
def load_generation(year):
    """-> (gen_pm [plant_id, month, netgen], fuel [plant_id, fuel] = dominant thermal fuel)."""
    df, fuel_code, month_cols = read_page1(year)
    gen_pm = (df.melt(id_vars=["plant_id"], value_vars=month_cols, var_name="month_name", value_name="netgen")
              .assign(month=lambda d: d["month_name"].str.extract(r"(?i)netgen[\s_]+(\w+)")[0]
                      .str.lower().str[:3].map(MONTH_BY_ABBR))
              .dropna(subset=["month"])
              .groupby(["plant_id", "month"], as_index=False)["netgen"].sum())
    # The plant's fuel is the thermal fuel with the most annual generation.
    fuel = (df.assign(fuel=lambda d: d[fuel_code].map(FUEL_CODE_MAP), annual=lambda d: d[month_cols].sum(axis=1))
            .dropna(subset=["fuel"])
            .groupby(["plant_id", "fuel"], as_index=False)["annual"].sum()
            .sort_values("annual", ascending=False)
            .drop_duplicates("plant_id")
            [["plant_id", "fuel"]])
    return gen_pm, fuel


@cached("gastech")
def load_gas_tech(year):
    """-> [plant_id, gas_tech]: "Gas_CC" if combined-cycle movers make >= 50% of the
    plant's cooled (CC + ST) gas generation, else "Gas_ST"."""
    df, fuel_code, month_cols = read_page1(year)
    return (df.assign(annual=lambda d: d[month_cols].sum(axis=1),
                      mover=lambda d: d[col(d, "Prime Mover")].astype(str).str.strip())
            .loc[lambda d: (d[fuel_code].map(FUEL_CODE_MAP) == "Gas") & d["mover"].isin(CC_PRIME_MOVERS | {"ST"})]
            .assign(cc=lambda d: d["annual"].where(d["mover"].isin(CC_PRIME_MOVERS), 0.0))
            .groupby("plant_id")[["cc", "annual"]].sum()
            .loc[lambda d: d["annual"] > 0]
            .reset_index()
            .assign(gas_tech=lambda d: np.where(d["cc"] / d["annual"] >= 0.5, "Gas_CC", "Gas_ST"))
            [["plant_id", "gas_tech"]])


# --- EIA-923 8D (cooling) ------------------------------------------------------------------

def blank_mask(raw):
    """True where an 8D field was left unreported (NaN, '.', empty)."""
    return raw.isna() | raw.astype(str).str.strip().isin([".", "", "nan", "None"])


def cons_status(cons_mgal, all_blank):
    """positive / blank (every system left it blank) / zero."""
    return np.where(cons_mgal > 0, "positive", np.where(all_blank, "blank", "zero"))


def read_8d(year):
    """8D rows with an integer plant_id, volumes cons_mgal / wdr_mgal / dis_mgal and
    raw-blank flags _cons_blank etc. Rate-format years convert rate x hours to volume.

    Returns (df, hours column, month column).
    """
    lay = layout(year)
    df = read_zip_excel(eia923_zip(year), lay["cool_member"], lay["cool_sheet"], lay["cool_header"])
    hours, month = col(df, "Hours in Service"), col(df, "Month")
    kind = "Volume" if lay["cool_format"] == "volume" else "Rate"
    fields = {"cons": col(df, f"Consumption {kind}"), "wdr": col(df, f"Withdrawal {kind}"),
              "dis": col(df, f"Discharge {kind}")}
    if lay["cool_format"] == "volume":
        volumes = {f"{name}_mgal": lambda d, c=c: d[c] for name, c in fields.items()}
    else:
        volumes = {f"{name}_mgal": lambda d, c=c: d[c] * d[hours] * CFS_HOUR_TO_MGAL for name, c in fields.items()}
    df = (df.assign(**{f"_{name}_blank": blank_mask(df[c]) for name, c in fields.items()})
          .assign(**{c: lambda d, c=c: pd.to_numeric(d[c].replace(".", np.nan), errors="coerce")
                     for c in (hours, *fields.values(), month)})
          .pipe(common.coerce_plant_id, col(df, "Plant ID"))
          .assign(**volumes))
    return df, hours, month


@cached("cool")
def load_cooling(year):
    """8D -> plant-month [plant_id, month, cons_mgal, wdr_mgal, dis_mgal, cool_hours,
    cons_all_blank, wdr_all_blank, dis_all_blank, cons_status, cool_class].

    Volumes are summed over a plant's cooling systems. cooling hours are the max,
    a field is all-blank when every system left it blank. cool_class is the plant's
    dominant class by withdrawal + consumption.
    """
    lay = layout(year)
    df, hours, month = read_8d(year)
    if "8d" in lay["type_source"]:
        df = df.assign(cool_class=lambda d: d[col(d, "Type of Cooling System")].map(normalize_cooling_type))
    else:
        df = df.assign(cool_class=None)
    if "860" in lay["type_source"]:
        t860 = load_cooling_types_860(year)
        # 2010-2012 8D has plant-level rows (cooling id 'PLANT'): those take the plant's modal class.
        plant_mode = (t860.groupby("plant_id")["cool_class_860"]
                      .agg(lambda s: s.mode().iloc[0]).rename("cool_class_plant"))
        df = (df.assign(cooling_id=lambda d: norm_cooling_id(d[col(d, "Cooling System ID")]))
              .merge(t860, on=["plant_id", "cooling_id"], how="left")
              .merge(plant_mode, left_on="plant_id", right_index=True, how="left")
              .assign(cool_class=lambda d: d["cool_class"].fillna(d["cool_class_860"]).fillna(d["cool_class_plant"])))

    pm = (df.groupby(["plant_id", month])
          .agg(cons_mgal=("cons_mgal", "sum"), wdr_mgal=("wdr_mgal", "sum"),
               dis_mgal=("dis_mgal", "sum"), cool_hours=(hours, "max"),
               cons_all_blank=("_cons_blank", "all"), wdr_all_blank=("_wdr_blank", "all"),
               dis_all_blank=("_dis_blank", "all"))
          .reset_index()
          .rename(columns={month: "month"})
          .assign(cons_status=lambda d: cons_status(d["cons_mgal"], d["cons_all_blank"])))
    dominant = (df.assign(water_proxy=lambda d: d["wdr_mgal"].fillna(0) + d["cons_mgal"].fillna(0))
                .groupby(["plant_id", "cool_class"], as_index=False)["water_proxy"].sum()
                .sort_values("water_proxy", ascending=False)
                .drop_duplicates("plant_id")
                [["plant_id", "cool_class"]])
    return pm.merge(dominant, on="plant_id", how="left")


def plant_modal(codes, column):
    """plant_id -> the plant's most common non-blank code (ties alphabetical)."""
    return codes.dropna(subset=[column]).groupby("plant_id")[column].agg(lambda s: s.mode().iloc[0])


def attribute_water_codes(rows, year, column, codes_by_year):
    """Give each 8D row a `column` code (water_type or water_source) and its provenance.

    Fallbacks: "system" = the (plant, cooling system) code that year (2010 uses 2011)
    "plant_year" = the plant's modal code that year (reaches 'PLANT' rows)
    "plant_adjacent" = the plant's modal code in the nearest year that has one
    "none" -> "unknown".
    """
    have = sorted(codes_by_year)
    base = common.clamp_year(year, have)
    merged = rows.merge(codes_by_year[base][["plant_id", "cooling_id", column]],
                        on=["plant_id", "cooling_id"], how="left")
    system = merged[column]
    plant_year = system.where(system.notna(), merged["plant_id"].map(plant_modal(codes_by_year[base], column)))
    filled = plant_year
    for y in sorted((y for y in have if y != base), key=lambda y: (abs(y - base), y)):
        if filled.notna().all():
            break
        filled = filled.where(filled.notna(), merged["plant_id"].map(plant_modal(codes_by_year[y], column)))
    attr = np.select([system.notna(), plant_year.notna(), filled.notna()],
                     ["system", "plant_year", "plant_adjacent"], "none")
    return merged.assign(**{column: filled.fillna("unknown"), f"{column}_attr": attr})


@cached("wtype")
def load_cooling_water_types(year):
    """8D x EIA-860 water codes -> raw reported volumes per plant-month and
    (water_type, water_source, water_type_attr): [..., cons_mgal, wdr_mgal, n_rows]."""
    df, _, month = read_8d(year)
    codes = {y: load_water_codes_860(y) for y in WATER_CODE_YEARS}
    return (df.assign(cooling_id=lambda d: norm_cooling_id(d[col(d, "Cooling System ID")]))
            [["plant_id", month, "cooling_id", "cons_mgal", "wdr_mgal"]]
            .rename(columns={month: "month"})
            .pipe(attribute_water_codes, year, "water_type", codes)
            .pipe(attribute_water_codes, year, "water_source", codes)
            .assign(n_rows=1)
            .groupby(["plant_id", "month", "water_type", "water_source", "water_type_attr"], as_index=False)
            .agg(cons_mgal=("cons_mgal", "sum"), wdr_mgal=("wdr_mgal", "sum"), n_rows=("n_rows", "sum")))


# --- Plant -> eGRID subregion --------------------------------------------------------------

@functools.cache
def egrid2014_subregions():
    return (pd.read_excel(config.EGRID_2014_XLSX, sheet_name="PLNT14", header=1, usecols=["ORISPL", "SUBRGN"])
            .dropna(subset=["ORISPL", "SUBRGN"])
            .pipe(common.coerce_plant_id, "ORISPL")
            .rename(columns={"SUBRGN": "egrid_subregion"})
            [["plant_id", "egrid_subregion"]]
            .drop_duplicates("plant_id"))


@cached("sub")
def load_plant_subregion(year):
    """plant_id -> eGRID subregion from the 2023-snapshot crosswalk.

    before 2014 this misses plants retired by 2023, so eGRID2014's plant list is added.
    (Plants retired 2014-2022 are unmapped in those years: they count in
    the national factors but not in the regional mix. Need to fix this)
    """
    xw = (pd.read_csv(config.PLANT_XWALK_CSV, usecols=["plant_id", "egrid_subregion"])
          .dropna(subset=["egrid_subregion"])
          .drop_duplicates("plant_id"))
    if year < 2014:
        extra = egrid2014_subregions()
        xw = pd.concat([xw, extra.loc[lambda d: ~d["plant_id"].isin(xw["plant_id"])]], ignore_index=True)
    return xw


# --- Reporting-history panel (zero/blank screen, rule B) ------------------------------------

def build_panel_year(year):
    """Raw 8D x generation plant-months with netgen > 0 (no gamma filter):
    [plant_id, year, month, netgen, cons_mgal, cons_status]."""
    df, _, month = read_8d(year)
    cons = (df.groupby(["plant_id", month])
            .agg(cons_mgal=("cons_mgal", "sum"), cons_all_blank=("_cons_blank", "all"))
            .reset_index()
            .rename(columns={month: "month"})
            .assign(cons_status=lambda d: cons_status(d["cons_mgal"], d["cons_all_blank"]),
                    month=lambda d: d["month"].astype(int)))
    gen_pm, _ = load_generation(year)
    return (gen_pm.merge(cons[["plant_id", "month", "cons_mgal", "cons_status"]], on=["plant_id", "month"], how="inner")
            .loc[lambda d: d["netgen"] > 0]
            .assign(year=year)
            [["plant_id", "year", "month", "netgen", "cons_mgal", "cons_status"]])


def load_panel():
    """The 2014-2025 panel, read from PANEL_CACHE_DIR/panel_<year>.csv (built if missing).

    Always read back from CSV: the in-memory frame differs in the last bits.
    """
    frames = []
    for year in range(2014, 2026):
        path = config.PANEL_CACHE_DIR / f"panel_{year}.csv"
        if not path.exists():
            config.PANEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            build_panel_year(year).to_csv(path, index=False)
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)
