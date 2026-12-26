"""Distances, and prices for places the truck data does not cover. Used by testing and the app."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features import distance_curve

PLACES = json.loads((Path(__file__).resolve().parent.parent / "reference/truck_places.json").read_text())
# Middle road distance divided by straight-line distance, over 229 USDA routes since 2022.
ROAD_FACTOR = 1.17
# A place this close to a priced area and city uses that route's own prices.
ORIGIN_MILES, CITY_MILES = 100, 75
# Prices for uncovered places are scored in groups, by how far away the nearest route is.
GAPS = {"Under 300 miles": 300, "300 to 600 miles": 600, "Over 600 miles": float("inf")}
# How fast a route counts for less as it gets further away. Chosen on 2024, the tuning year.
FADE_MILES = 200


def air_miles(a, b) -> np.ndarray:
    """Straight-line miles between [latitude, longitude] pairs."""
    a, b = np.radians(np.asarray(a, dtype=float)), np.radians(np.asarray(b, dtype=float))
    half = (np.sin((a[..., 0] - b[..., 0]) / 2) ** 2
            + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2)
    return 3958.8 * 2 * np.arcsin(np.sqrt(half))


def centres(kind: str, names) -> np.ndarray:
    """Middle of each area or city; NaN when it has no location on file."""
    table = PLACES[kind]
    return np.array([table.get(n, (np.nan, np.nan)) for n in names], dtype=float).reshape(-1, 2)


def nearby(lanes: pd.DataFrame, start, end) -> pd.DataFrame:
    """Adds how far each route's two ends are from the wanted places, and its weight."""
    from_start = air_miles(centres("origins", lanes["origin"]), start)
    from_end = air_miles(centres("destinations", lanes["destination"]), end)
    return lanes.assign(from_start=from_start, from_end=from_end,
                        weight=np.exp(-(from_start + from_end) / FADE_MILES))


def gap_group(near: pd.DataFrame) -> str:
    """Group for the nearest route, measured at whichever of its ends is further off."""
    miles = np.maximum(near["from_start"], near["from_end"]).min()
    return next(name for name, limit in GAPS.items() if miles < limit)


def own_route(near: pd.DataFrame):
    """The route that covers both places, or None."""
    close = near[(near["from_start"] <= ORIGIN_MILES) & (near["from_end"] <= CITY_MILES)]
    return None if close.empty else close.loc[(close["from_start"] + close["from_end"]).idxmin()]


def blend(near: pd.DataFrame, gap, miles: float, curve) -> float:
    """Log price per mile. gap is how far each route's price is above the usual price at its
    distance; nearer routes count for more."""
    gap = np.asarray(gap, dtype=float)
    ok = ~np.isnan(gap)
    return float(np.average(gap[ok], weights=near["weight"].to_numpy()[ok])
                 + distance_curve([miles], curve)[0])
