"""Loads the trained models and turns a request into a price."""
import csv
import json
import logging
import re
from datetime import date as Date
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml.features import MAX_WEEKS_AHEAD, TruckHistory, rail_features
from ml.models import MODELS, NAMES

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "models"
log = logging.getLogger("uvicorn.error")

APP = json.loads((FOLDER / "app.json").read_text())
LAST_TRUCK_DATE = Date.fromisoformat(APP["truck_last"])
LAST_FORECAST_DATE = LAST_TRUCK_DATE + timedelta(weeks=MAX_WEEKS_AHEAD)
LANES = {(l["origin"], l["destination"]): l for l in APP["truck_lanes"]}


class BadRequest(ValueError):
    """The request is valid JSON but cannot be priced. The message is shown to the user."""


def load_models(kind: str) -> list:
    """All trained models for a kind of freight, best on the tuning dates first."""
    found = []
    for library, wrapper in MODELS.items():
        report = FOLDER / f"{kind}_{library}.json"
        if not report.exists():
            continue
        try:
            model = wrapper(kind).load(FOLDER / f"{kind}_{library}.{wrapper.suffix}")
        except Exception as error:  # a library that cannot start must not stop the others
            log.warning("%s is not available: %s", NAMES[library], str(error).strip().split("\n")[0])
            continue
        found.append({"library": library, "model": model, "report": json.loads(report.read_text())})
    if not found:
        raise RuntimeError(f"No {kind} model could be loaded. Run ml.train first.")
    return sorted(found, key=lambda m: m["report"]["tune"]["mean_error"])


TRUCK, RAIL = load_models("truck"), load_models("rail")


HISTORY = pd.read_csv(FOLDER / "truck_history.csv.gz", parse_dates=["date"])
DIESEL = pd.read_csv(FOLDER / "diesel_history.csv.gz", parse_dates=["date"])
FEATURES = {m["library"]: TruckHistory(HISTORY, DIESEL, m["report"]["curve"]) for m in TRUCK}


def money_range(log_price: float, limits, miles: float, units: float = 1) -> dict:
    price, low, high = (float(np.exp(log_price + shift)) for shift in (0, *limits))
    trip = miles * units
    return {"per_mile": round(price, 2), "per_mile_low": round(low, 2), "per_mile_high": round(high, 2),
            "total": round(price * trip), "total_low": round(low * trip), "total_high": round(high * trip)}


def compare(models, values) -> list:
    return [{"name": NAMES[m["library"]], "per_mile": round(float(np.exp(v)), 2)}
            for m, v in zip(models, values)]


def truck(origin: str, destination: str, day: Date) -> dict:
    lane = LANES.get((origin, destination))
    if lane is None:
        raise BadRequest("There are no recent prices for this route. Choose another one.")
    if not LAST_TRUCK_DATE <= day <= LAST_FORECAST_DATE:
        raise BadRequest(f"Choose a date from {LAST_TRUCK_DATE} to {LAST_FORECAST_DATE}.")
    weeks = max(1, -(-(day - LAST_TRUCK_DATE).days // 7))
    row = pd.DataFrame([{"date": pd.Timestamp(day), "origin": origin, "destination": destination,
                         "region": lane["region"], "distance": lane["miles"]}])
    values = []
    for m in TRUCK:
        x = FEATURES[m["library"]].features(row, np.array([weeks]))
        values.append(float(m["model"].predict(x)[0] + x["base"].iloc[0]))
    report = TRUCK[0]["report"]
    band = next(k for k in report["ranges"] if weeks <= int(k.split("-")[1]))
    past = HISTORY[(HISTORY["origin"] == origin) & (HISTORY["destination"] == destination)]
    year_ago = past[(past["date"] - pd.Timestamp(day - timedelta(weeks=52))).abs() <= pd.Timedelta(weeks=3)]
    latest = past.iloc[-1]
    return {
        **money_range(values[0], report["ranges"][band], lane["miles"]),
        "miles": lane["miles"], "weeks_ahead": weeks, "models": compare(TRUCK, values),
        "range_pct": round(report["range_test_pct"]),
        "typical_error_pct": round(report["by_weeks_ahead"][band]["model"]["median_error_pct"]),
        "latest": {"date": str(latest["date"].date()), "per_mile": round(float(latest["rpm"]), 2)},
        "year_ago": None if year_ago.empty else round(float(year_ago["rpm"].mean()), 2),
    }


def rail(origin: str, destination: str, day: Date, mode: str, commodity: str, car_type: str,
         owner: str, hazard: bool, carloads: int, tons: float, miles: Optional[float]) -> dict:
    known = APP["rail_miles"].get(f"{origin}>{destination}")
    if origin not in APP["rail_areas"] or destination not in APP["rail_areas"]:
        raise BadRequest("Choose both areas from the list.")
    if commodity not in APP["rail_goods"] or car_type not in APP["rail_cars"]:
        raise BadRequest("Choose the goods and the equipment from the list.")
    if miles is None:
        if known is None:
            raise BadRequest("The data has no shipments between these areas. Enter the rail miles.")
        miles = known[0]
    if miles < 50:
        raise BadRequest("Rail prices are only reliable from 50 miles.")
    limit = 30 if mode == "intermodal" else 130
    if tons > limit:
        raise BadRequest(f"One {'container' if mode == 'intermodal' else 'rail car'} holds at most {limit} tons.")
    row = pd.DataFrame([{
        "date": pd.Timestamp(day), "lane": f"{origin}>{destination}", "origin": origin,
        "destination": destination, "car_type": car_type, "commodity": commodity, "owner": owner,
        "mode": mode, "hazard": "yes" if hazard else "no", "miles": float(miles),
        "carloads": float(carloads), "tons_per_unit": float(tons)}])
    x = rail_features(row)
    values = [float(m["model"].predict(x)[0]) for m in RAIL]
    report = RAIL[0]["report"]
    return {
        **money_range(values[0], report["ranges"][mode], miles, carloads),
        "miles": miles, "units": carloads, "models": compare(RAIL, values),
        "range_pct": round(report["range_test_pct"]),
        "typical_error_pct": round(report["by_mode"][mode]["model"]["median_error_pct"]),
        "similar": known[1] if known else 0,
    }


def read_bands(name: str, column: str) -> list:
    """[(lowest value in the band, its label, median quote)], from the lowest band up."""
    with open(ROOT / "reference" / name, newline="") as file:
        rows = list(csv.DictReader(file))
    out = []
    for row in rows:
        label = row[column]
        first = float(re.search(r"[\d,]+", label).group().replace(",", ""))
        out.append((0.0 if label.startswith("Under") else first, label,
                    float(row["cheapest_quote_median_usd"])))
    return out


BY_WEIGHT = read_bands("ltl_weight_bands.csv", "shipment_weight_band")
BY_DISTANCE = read_bands("ltl_distance_bands.csv", "distance_band")


def ltl(miles: float, pounds: float) -> dict:
    """A lookup in published medians of real quotes. Not a model: no free shipment data exists."""
    weight = [b for b in BY_WEIGHT if pounds >= b[0]][-1]
    distance = [b for b in BY_DISTANCE if miles >= b[0]][-1]
    low, high = sorted([weight[2], distance[2]])
    return {"total_low": round(low), "total_high": round(high),
            "per_mile_low": round(low / miles, 2), "per_mile_high": round(high / miles, 2),
            "miles": miles, "by_weight": {"band": weight[1], "quote": weight[2]},
            "by_distance": {"band": distance[1], "quote": distance[2]}}


def options() -> dict:
    names = json.loads((ROOT / "reference/origin_names.json").read_text())
    names = {o: names.get(o, o.title()) for o, _ in LANES}
    return {**APP, "origin_names": names, "truck_until": str(LAST_FORECAST_DATE)}


def accuracy() -> dict:
    keep = ("test", "simple_test", "test_from", "test_to", "learn_rows", "range_test_pct", "importance")
    return {kind: [{"name": NAMES[m["library"]], **{k: m["report"][k] for k in keep}} for m in models]
            for kind, models in (("truck", TRUCK), ("rail", RAIL))}
