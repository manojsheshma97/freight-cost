"""Turns raw records into model inputs. Training and the app both use this file."""
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

MAX_WEEKS_AHEAD = 26
SEASON_YEARS = 5
# How far back the inputs look: five years, plus the forecast and the eight weeks before it.
WEEKS_NEEDED = 52 * SEASON_YEARS + MAX_WEEKS_AHEAD + 12

TRUCK_CATEGORIES = ["origin", "destination", "region"]
TRUCK_NUMBERS = [
    "log_miles", "week_sin", "week_cos", "weeks_ahead", "lane_recent", "origin_recent",
    "lane_latest", "lane_season", "market_season", "diesel_change", "supply",
    "market_month", "market_half_year", "lane_usual_change", "origin_usual_change", "market_usual_change",
]
RAIL_CATEGORIES = ["lane", "origin", "destination", "car_type", "commodity", "owner", "mode", "hazard"]
RAIL_NUMBERS = ["log_miles", "carloads", "tons_per_unit", "week_sin", "week_cos"]


def columns(kind: str):
    if kind == "truck":
        return TRUCK_CATEGORIES, TRUCK_NUMBERS
    return RAIL_CATEGORIES, RAIL_NUMBERS


def day_number(dates) -> np.ndarray:
    return pd.DatetimeIndex(dates).values.astype("datetime64[D]").astype("int64")


def add_season(out: pd.DataFrame, dates) -> None:
    angle = 2 * np.pi * pd.DatetimeIndex(dates).dayofyear.values / 365.25
    out["week_sin"], out["week_cos"] = np.sin(angle), np.cos(angle)


# ---------- truck ----------

def clean_truck(raw: pd.DataFrame) -> pd.DataFrame:
    rows = raw.dropna(subset=["distance", "rpm"]).copy()
    rows["date"] = pd.to_datetime(rows["date"])
    # One lane can have several prices in a week, one per crop. Average them to one row.
    return (rows.groupby(["date", "region", "origin", "destination"], as_index=False)
            .agg(distance=("distance", "first"), rpm=("rpm", "mean"),
                 availability=("availability", "mean"))
            .sort_values("date", ignore_index=True))


def distance_curve(miles, curve: Sequence[float]) -> np.ndarray:
    """Typical log price per mile at a distance: short trips cost more per mile."""
    return np.polyval(curve, np.log(np.asarray(miles, dtype=float)))


class WindowMean:
    """Average of a value over any span of past days, separately for each key."""

    def __init__(self, keys, days: np.ndarray, values):
        frame = pd.DataFrame({"key": keys, "day": days, "value": values}).dropna().sort_values("day")
        self.groups: Dict[str, tuple] = {
            key: (g["day"].to_numpy(), np.concatenate([[0.0], g["value"].cumsum()]))
            for key, g in frame.groupby("key")
        }

    def mean(self, keys, first_day: np.ndarray, last_day: np.ndarray) -> np.ndarray:
        """Average from first_day to last_day, both included. NaN when there is nothing."""
        out = np.full(len(last_day), np.nan)
        for key, where in pd.Series(np.arange(len(last_day))).groupby(np.asarray(keys)):
            if key not in self.groups:
                continue
            days, sums = self.groups[key]
            index = where.to_numpy()
            low = np.searchsorted(days, first_day[index], "left")
            high = np.searchsorted(days, last_day[index], "right")
            count = high - low
            found = count > 0
            out[index[found]] = (sums[high] - sums[low])[found] / count[found]
        return out


class TruckHistory:
    """Past truck and diesel prices. Only ever looks at days up to a row's cutoff."""

    def __init__(self, truck: pd.DataFrame, diesel: pd.DataFrame, curve: Sequence[float]):
        self.curve = list(curve)
        days = day_number(truck["date"])
        gap = np.log(truck["rpm"].to_numpy()) - distance_curve(truck["distance"], curve)
        lane = truck["origin"] + ">" + truck["destination"]
        self.lane = WindowMean(lane.to_numpy(), days, gap)
        self.origin = WindowMean(truck["origin"].to_numpy(), days, gap)
        self.market = WindowMean(np.full(len(truck), "all"), days, gap)
        self.supply = WindowMean(truck["origin"].to_numpy(), days, truck["availability"].to_numpy())
        self.diesel = WindowMean(np.full(len(diesel), "all"), day_number(diesel["date"]),
                                 np.log(diesel["diesel_price"].to_numpy()))

    @staticmethod
    def usual_change(table: WindowMean, keys, day: np.ndarray, cutoff: np.ndarray) -> np.ndarray:
        """How much prices moved between these two times of year, averaged over past years."""
        years = [table.mean(keys, day - 364 * y - 21, day - 364 * y + 21)
                 - table.mean(keys, cutoff - 364 * y - 55, cutoff - 364 * y)
                 for y in range(1, SEASON_YEARS + 1)]
        # Series.mean skips years without prices and gives NaN when there are none.
        return pd.DataFrame(years).mean().to_numpy()

    def features(self, rows: pd.DataFrame, weeks_ahead: np.ndarray, newest=None) -> pd.DataFrame:
        """rows needs date, origin, destination, region and distance. Uses prices up to
        weeks_ahead before each date, or up to the date newest when it is given."""
        day = day_number(rows["date"])
        cutoff = day - 7 * np.asarray(weeks_ahead) if newest is None else np.full(len(day), day_number([newest])[0])
        lane = (rows["origin"] + ">" + rows["destination"]).to_numpy()
        origin, every = rows["origin"].to_numpy(), np.full(len(rows), "all")
        recent = lambda table, keys, span: table.mean(keys, cutoff - span + 1, cutoff)
        # Same season last year: always older than the cutoff, as MAX_WEEKS_AHEAD is 26.
        season = lambda table, keys: table.mean(keys, day - 7 * 55, day - 7 * 49)

        out = rows[TRUCK_CATEGORIES].reset_index(drop=True).copy()
        market = recent(self.market, every, 56)
        last_year = season(self.market, every)
        out["log_miles"] = np.log(rows["distance"].to_numpy(dtype=float))
        add_season(out, rows["date"])
        out["weeks_ahead"] = np.asarray(weeks_ahead, dtype=float)
        out["lane_recent"] = recent(self.lane, lane, 56) - market
        out["origin_recent"] = recent(self.origin, origin, 56) - market
        out["lane_season"] = season(self.lane, lane) - last_year
        out["market_season"] = last_year - self.market.mean(every, cutoff - 7 * 52 - 55, cutoff - 7 * 52)
        out["diesel_change"] = recent(self.diesel, every, 14) - recent(self.diesel, every, 91)
        out["supply"] = recent(self.supply, origin, 28)
        # Which way the whole market is moving, over a short and a longer span.
        out["market_month"] = recent(self.market, every, 14) - market
        out["market_half_year"] = market - recent(self.market, every, 182)
        for name, table, keys in (("lane", self.lane, lane), ("origin", self.origin, origin),
                                  ("market", self.market, every)):
            out[f"{name}_usual_change"] = self.usual_change(table, keys, day, cutoff)
        # The model predicts the change from the lane's own recent price, so it can follow
        # prices that are higher than anything in its training years.
        level = (out["lane_recent"].fillna(out["origin_recent"]).fillna(0)).to_numpy()
        out["base"] = distance_curve(rows["distance"], self.curve) + market + level
        out["lane_latest"] = recent(self.lane, lane, 14) - market - level
        return out


# ---------- rail ----------

def clean_rail(raw: pd.DataFrame) -> pd.DataFrame:
    rows = raw.copy()
    rows["date"] = pd.to_datetime(rows["waybilldate"])
    intermodal = rows["numoftofc_cofc"] > 0
    units = rows["numoftofc_cofc"].where(intermodal, rows["numberofcarloads"])
    out = pd.DataFrame({
        "date": rows["date"],
        "lane": rows["originbea"] + ">" + rows["terminationbea"],
        "origin": rows["originbea"], "destination": rows["terminationbea"],
        "car_type": rows["stbcartype"], "commodity": rows["stcc2"],
        "owner": rows["carownershipcatcode"].fillna("?"),
        "mode": np.where(intermodal, "intermodal", "carload"),
        "hazard": np.where(rows["hazardbulkboxcar"] == "H", "yes", "no"),
        "miles": rows["shortlinemiles"].astype(float),
        "carloads": units.astype(float),
        "tons_per_unit": (rows["billedweightintons"] / units).replace(0, np.nan),
        "rpm": rows["freightrevenue"] / units / rows["shortlinemiles"],
    })
    # Miles are rounded up to ten, so very short trips have unreliable prices per mile.
    # Prices in the outer 0.1% are mostly token or masked amounts.
    out = out[out["miles"] >= 50]
    low, high = out["rpm"].quantile([0.001, 0.999])
    return out[out["rpm"].between(low, high)].sort_values("date", ignore_index=True)


# Rail errors and ranges are kept apart by how much history a pair of areas has. Few containers
# move between areas with little history, so that group holds containers and rail cars together.
LITTLE_HISTORY = 20
HISTORY = ["Under 20 past shipments"] + [
    f"{mode}, {many}" for mode in ("carload", "intermodal")
    for many in ("20 to 499 past shipments", "500 or more past shipments")]


def history_group(mode: str, count: float) -> str:
    if count < LITTLE_HISTORY:
        return HISTORY[0]
    return f"{mode}, {'20 to 499' if count < 500 else '500 or more'} past shipments"


def rail_features(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows[RAIL_CATEGORIES + ["carloads", "tons_per_unit"]].reset_index(drop=True).copy()
    out["log_miles"] = np.log(rows["miles"].to_numpy(dtype=float))
    add_season(out, rows["date"])
    out["base"] = 0.0
    return out


def read_rail(path) -> pd.DataFrame:
    codes = ["originbea", "terminationbea", "stbcartype", "stcc2"]
    return clean_rail(pd.read_csv(path, dtype={c: str for c in codes}))
