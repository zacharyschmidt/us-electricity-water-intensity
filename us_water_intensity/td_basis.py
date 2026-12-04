"""Intensity multiplier per year: 1 on the busbar basis (the default), or
1 / (1 - T&D loss share) from data/td_losses_by_year.csv when APPLY_TD_LOSSES is True.
"""

import pandas as pd

from us_water_intensity import common, config

APPLY_TD_LOSSES = False


def delivered_factor_table():
    """{year: 1 / (1 - loss_share)}: measured MER rows through the anchor year, AEO rows after."""
    td = (pd.read_csv(config.TD_LOSSES_CSV)
          .loc[lambda df: ((df["source"] == "mer") & (df["year"] <= config.ANCHOR_YEAR))
               | ((df["source"] != "mer") & (df["year"] > config.ANCHOR_YEAR))])
    return dict(zip(td["year"].astype(int), td["delivered_factor"].astype(float)))


def td_factor_lookup():
    """Function year -> intensity multiplier."""
    if not APPLY_TD_LOSSES:
        return lambda year: 1.0
    table = delivered_factor_table()
    return lambda year: table[common.clamp_year(year, table)]
