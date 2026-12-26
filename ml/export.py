"""Writes the small data files the app needs next to the models. Run after training.

Run: .venv/bin/python -m ml.export
"""
import json
from pathlib import Path

import pandas as pd

from ml.features import clean_truck, read_rail

ROOT = Path(__file__).resolve().parent.parent
CAR_TYPES = {
    "37": "Plain box car", "38": "Equipped box car", "39": "Plain gondola", "40": "Equipped gondola",
    "41": "Covered hopper", "42": "Open hopper, general service", "43": "Open hopper, special service",
    "44": "Refrigerator car, mechanical", "45": "Refrigerator car, non-mechanical",
    "46": "Container or trailer flat car", "47": "Multi-level flat car (vehicles)",
    "49": "Flat car", "50": "Tank car, under 22,000 gallons", "51": "Tank car, 22,000 gallons or more",
    "52": "Other car",
}


def proof(kind: str) -> None:
    """Joins both libraries' test predictions, so anyone can recompute the scores."""
    one, two = (pd.read_csv(ROOT / f"data/proof_{kind}_{lib}.csv", dtype={"origin": str, "destination": str})
                for lib in ("xgboost", "catboost"))
    if not one["real_price"].equals(two["real_price"]):
        raise SystemExit(f"The two {kind} models were tested on different prices. Train both again.")
    one.assign(catboost=two["catboost"]).to_csv(ROOT / f"models/proof_{kind}.csv.gz", index=False)


def describe(raw, kept, date, price, source, dataset, about, cleaning) -> dict:
    """Size, dates and quality checks for one source file."""
    days = pd.to_datetime(raw[date])
    prices = raw[price].astype(float)
    return {"name": about, "dataset": dataset, "source": source, "raw_rows": len(raw), "used_rows": kept,
            "from": str(days.min().date()), "to": str(days.max().date()),
            "columns": raw.shape[1], "missing_price_pct": round(float(100 * prices.isna().mean()), 2),
            "repeated_rows": int(raw.duplicated().sum()), "lowest": round(float(prices.min()), 2),
            "highest": round(float(prices.max()), 2), "price_column": price, "cleaning": cleaning}


def main() -> None:
    truck = clean_truck(pd.read_csv(ROOT / "data/truck.csv.gz"))
    diesel = pd.read_csv(ROOT / "data/diesel.csv.gz", parse_dates=["date"]).dropna()
    last = truck["date"].max()
    # The features look back at most 55 weeks before a date, plus one year for the season.
    recent = truck[truck["date"] >= last - pd.Timedelta(weeks=125)]
    recent.round(4).to_csv(ROOT / "models/truck_history.csv.gz", index=False)
    diesel[diesel["date"] >= last - pd.Timedelta(weeks=125)].to_csv(
        ROOT / "models/diesel_history.csv.gz", index=False)

    # Offer only lanes with prices in the last year and enough of them to learn from.
    past_year = recent[recent["date"] > last - pd.Timedelta(weeks=52)]
    lanes = (past_year.groupby(["origin", "destination"])
             .agg(region=("region", "last"), miles=("distance", "last"), n=("rpm", "size"))
             .reset_index())
    lanes = lanes[lanes["n"] >= 8].drop(columns="n")

    rail = read_rail(ROOT / "data/rail.csv.gz")
    raw = pd.read_csv(ROOT / "data/rail.csv.gz", dtype=str, usecols=["stcc2", "stcc_2_description"])
    names = raw.drop_duplicates("stcc2").set_index("stcc2")["stcc_2_description"]
    goods = rail["commodity"].value_counts()
    goods = goods[goods >= 200].index
    cars = rail["car_type"].value_counts()
    areas = json.loads((ROOT / "reference/rail_areas.json").read_text())
    used = sorted(set(rail["origin"]) | set(rail["destination"]))
    pairs = rail.groupby(["origin", "destination"])["miles"].agg(["median", "size"])
    usual_car = (rail[rail["mode"] == "carload"].groupby("commodity")["car_type"]
                 .agg(lambda s: s.value_counts().index[0]))
    bundle = {
        "truck_last": str(last.date()),
        "truck_lanes": lanes.to_dict("records"),
        "rail_years": [int(rail["date"].dt.year.min()), int(rail["date"].dt.year.max())],
        "rail_areas": {code: areas[code] for code in used},
        "rail_goods": {code: names[code] for code in sorted(goods, key=lambda c: names[c])},
        "rail_cars": {c: n for c, n in CAR_TYPES.items() if cars.get(c, 0) >= 100},
        "rail_usual_car": {c: usual_car[c] for c in goods if c in usual_car},
        "rail_miles": {f"{o}>{d}": [int(r["median"]), int(r["size"])]
                       for (o, d), r in pairs.iterrows()},
    }
    (ROOT / "models/app.json").write_text(json.dumps(bundle, separators=(",", ":")))
    for kind in ("truck", "rail"):
        proof(kind)
    site = "https://agtransport.usda.gov/d/"
    raw_truck = pd.read_csv(ROOT / "data/truck.csv.gz")
    raw_rail = pd.read_csv(ROOT / "data/rail.csv.gz", dtype={"originbea": str, "terminationbea": str})
    raw_diesel = pd.read_csv(ROOT / "data/diesel.csv.gz")
    (ROOT / "models/data.json").write_text(json.dumps([
        describe(raw_truck, len(truck), "date", "rpm", site + "acar-e3r8", "acar-e3r8",
                 "USDA refrigerated truck rates",
                 "Rows without a price or distance are dropped. Prices for different crops on the same "
                 "route and week are averaged into one."),
        describe(raw_rail, len(rail), "waybilldate", "freightrevenue", site + "xve5-xb56", "xve5-xb56",
                 "Federal rail waybill sample",
                 "Two fixed days from every month. Trips under 50 miles and the outer 0.1% of prices "
                 "per mile are dropped."),
        describe(raw_diesel, len(diesel), "date", "diesel_price", site + "x88w-atzp", "x88w-atzp",
                 "US diesel prices", "Weeks without a price are dropped."),
    ], indent=1))
    print(len(lanes), "truck lanes,", len(used), "rail areas,", len(pairs), "rail pairs")


if __name__ == "__main__":
    main()
