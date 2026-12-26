"""Loads the trained models and turns a request into a price."""
import csv
import hashlib
import json
import logging
import re
from datetime import date as Date
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from app import places
from ml.features import MAX_WEEKS_AHEAD, LITTLE_HISTORY, TruckHistory, distance_curve, history_group, rail_features
from ml.geo import blend, gap_group, nearby, own_route
from ml.models import MODELS, NAMES

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "models"
log = logging.getLogger("uvicorn.error")

APP = json.loads((FOLDER / "app.json").read_text())
LAST_TRUCK_DATE = Date.fromisoformat(APP["truck_last"])
LAST_FORECAST_DATE = LAST_TRUCK_DATE + timedelta(weeks=MAX_WEEKS_AHEAD)
ROUTES = pd.DataFrame(APP["truck_lanes"]).rename(columns={"miles": "distance"})
ORIGIN_NAMES = json.loads((ROOT / "reference/origin_names.json").read_text())
EQUIPMENT = json.loads((ROOT / "reference/equipment.json").read_text())
UNCOVERED = json.loads((FOLDER / "uncovered.json").read_text())
USDA = "https://agtransport.usda.gov/resource/acar-e3r8.json"
STALE_DAYS = 21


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


def trip(start_id: str, end_id: str) -> dict:
    """Where a trip starts and ends, and about how long it is."""
    start, end = places.find(start_id), places.find(end_id)
    if start is None or end is None:
        raise BadRequest("Choose both places from the list.")
    areas = [places.rail_area(p["spot"], APP["rail_areas"]) for p in (start, end)]
    miles = places.road_miles(start["spot"], end["spot"])
    known = APP["rail_miles"].get(">".join(areas))
    near = nearby(ROUTES, start["spot"], end["spot"])
    own = own_route(near)
    query = urlencode({"api": 1, "origin": start["label"], "destination": end["label"],
                       "travelmode": "driving"})
    return {"from": start["label"], "to": end["label"], "miles": miles,
            "covered": own is not None, "rail_from": areas[0], "rail_to": areas[1],
            "rail_miles": known[0] if known else miles, "map": f"https://www.google.com/maps/dir/?{query}"}


def records_link(origin: str, destination: str, first: Date, last: Date) -> str:
    """The USDA's own records for one route, in the browser."""
    text = lambda value: value.replace("'", "''")
    return USDA + "?" + urlencode({
        "$select": "date,origin,destination,commodity,distance,weeklow,weekhigh,rpm",
        "$where": f"origin='{text(origin)}' and destination='{text(destination)}' and date between "
                  f"'{first}T00:00:00' and '{last}T23:59:59'",
        "$order": "date"})


def route_prices(origin: str, destination: str) -> pd.DataFrame:
    return HISTORY[(HISTORY["origin"] == origin) & (HISTORY["destination"] == destination)]


def route_name(row) -> str:
    return f"{ORIGIN_NAMES.get(row['origin'], row['origin'].title())} to {row['destination'].title()}"


def no_model_guess(origin: str, destination: str, cutoff: Date) -> Optional[dict]:
    """The route's average over its last eight weeks: what to beat, and how to check it."""
    first = cutoff - timedelta(days=55)
    past = route_prices(origin, destination)
    past = past[past["date"].between(pd.Timestamp(first), pd.Timestamp(cutoff))]
    if past.empty:
        return None
    return {"per_mile": round(float(np.exp(np.log(past["rpm"]).mean())), 2), "from": str(first),
            "to": str(cutoff), "link": records_link(origin, destination, first, cutoff),
            "prices": [[str(r.date.date()), round(float(r.rpm), 2)] for r in past.itertuples()]}


def truck(start: str, end: str, day: Date, equipment: str, miles: Optional[float]) -> dict:
    where = [places.find(p) for p in (start, end)]
    if None in where:
        raise BadRequest("Choose both places from the list.")
    if not LAST_TRUCK_DATE <= day <= LAST_FORECAST_DATE:
        raise BadRequest(f"Choose a date from {LAST_TRUCK_DATE} to {LAST_FORECAST_DATE}.")
    miles = miles or places.road_miles(where[0]["spot"], where[1]["spot"])
    if miles < 100:
        raise BadRequest("Truck prices are only reliable from 100 miles.")
    weeks = max(1, -(-(day - LAST_TRUCK_DATE).days // 7))
    near = nearby(ROUTES, where[0]["spot"], where[1]["spot"])
    own = own_route(near)
    rows = near if own is None else near.loc[[own.name]]
    rows = rows.assign(date=pd.Timestamp(day))
    values = []
    for m in TRUCK:
        curve = m["report"]["curve"]
        x = FEATURES[m["library"]].features(rows, np.full(len(rows), weeks), newest=LAST_TRUCK_DATE)
        above = m["model"].predict(x) + x["base"].to_numpy() - distance_curve(rows["distance"], curve)
        values.append(blend(rows, above, miles, curve))

    gap = gap_group(near)
    report = TRUCK[0]["report"]
    band = next(k for k in report["ranges"] if weeks <= int(k.split("-")[1]))
    limits = report["ranges"][band] if own is not None else UNCOVERED["ranges"][gap]
    typical = report["by_weeks_ahead"][band]["model"] if own is not None else UNCOVERED["gaps"][gap]
    # The data is for refrigerated trailers. Others are scaled by published national averages.
    share = {k: t["per_mile"] / EQUIPMENT["types"]["reefer"]["per_mile"] for k, t in EQUIPMENT["types"].items()}
    scale = float(np.log(share[equipment]))
    out = {
        **money_range(values[0] + scale, limits, miles), "miles": miles, "weeks_ahead": weeks,
        "from": where[0]["label"], "to": where[1]["label"], "covered": own is not None,
        "equipment": equipment, "models": compare(TRUCK, values),
        "typical_error_pct": round(typical["median_error_pct"]),
        "by_equipment": [{"id": k, "name": EQUIPMENT["types"][k]["name"],
                          "per_mile": round(float(np.exp(values[0])) * s, 2),
                          "total": round(float(np.exp(values[0])) * s * miles)} for k, s in share.items()],
    }
    if own is None:
        out["gap"] = gap
        best = near.sort_values("weight", ascending=False).head(3)
        out["nearest"] = [{"route": route_name(r), "from_start": round(r["from_start"]),
                           "from_end": round(r["from_end"]),
                           "latest": round(float(route_prices(r["origin"], r["destination"])["rpm"].iloc[-1]), 2)}
                          for _, r in best.iterrows()]
        return out
    past = route_prices(own["origin"], own["destination"])
    year_ago = past[(past["date"] - pd.Timestamp(day - timedelta(weeks=52))).abs() <= pd.Timedelta(weeks=3)]
    shift = float(distance_curve([own["distance"]], report["curve"])[0]
                  - distance_curve([miles], report["curve"])[0])
    low, high = (round(float(np.exp(values[0] + shift + v)), 2) for v in limits)
    out.update({
        "route": route_name(own), "route_miles": own["distance"],
        "route_per_mile": round(float(np.exp(values[0] + shift)), 2), "route_range": [low, high],
        "latest": {"date": str(past.iloc[-1]["date"].date()), "per_mile": round(float(past.iloc[-1]["rpm"]), 2)},
        "year_ago": None if year_ago.empty else round(float(year_ago["rpm"].mean()), 2),
        "history": [[str(r.date.date()), round(float(r.rpm), 2)] for r in
                    past[past["date"] > pd.Timestamp(LAST_TRUCK_DATE - timedelta(weeks=104))].itertuples()],
        "no_model": no_model_guess(own["origin"], own["destination"], LAST_TRUCK_DATE),
    })
    return out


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
    similar = known[1] if known else 0
    group = history_group(mode, similar)
    return {
        **money_range(values[0], report["ranges"][group], miles, carloads),
        "miles": miles, "units": carloads, "models": compare(RAIL, values),
        "typical_error_pct": round(report["by_history"][group]["model"]["median_error_pct"]),
        "similar": similar, "covered": similar >= LITTLE_HISTORY,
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
    return {"truck_last": APP["truck_last"], "truck_until": str(LAST_FORECAST_DATE),
            "rail_years": APP["rail_years"], "rail_areas": APP["rail_areas"], "rail_goods": APP["rail_goods"],
            "rail_cars": APP["rail_cars"], "rail_usual_car": APP["rail_usual_car"],
            "equipment": EQUIPMENT, "typical_error_pct": {
                kind: round(models[0]["report"]["test"]["median_error_pct"])
                for kind, models in (("truck", TRUCK), ("rail", RAIL))}}


def health() -> dict:
    """For a quick check that everything loaded and the prices are still fresh."""
    age = (Date.today() - LAST_TRUCK_DATE).days
    missing = [f"{kind} {NAMES[lib]}" for kind, models in (("truck", TRUCK), ("rail", RAIL))
               for lib in NAMES if lib not in {m["library"] for m in models}]
    return {"status": "check" if missing or age > STALE_DAYS else "ok", "missing_models": missing,
            "truck_prices_age_days": age, "stale_after_days": STALE_DAYS}


@lru_cache(maxsize=1)
def files() -> list:
    return [{"name": f.name, "bytes": f.stat().st_size,
             "fingerprint": hashlib.sha256(f.read_bytes()).hexdigest()[:12]}
            for f in sorted(FOLDER.iterdir()) if f.suffix in (".ubj", ".cbm")]


def developer() -> dict:
    """Everything the Developer page shows, straight from the training reports."""
    read = lambda name: json.loads((FOLDER / name).read_text())
    return {"health": health(), "files": files(), "data": read("data.json"),
            "experiments": {kind: read(f"experiments_{kind}.json") for kind in ("truck", "rail")}, "uncovered": UNCOVERED, "equipment": EQUIPMENT,
            "origin_names": ORIGIN_NAMES,
            "models": {kind: [{"name": NAMES[m["library"]], **m["report"]} for m in models]
                       for kind, models in (("truck", TRUCK), ("rail", RAIL))}}
