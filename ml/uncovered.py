"""Tests prices for places the truck data does not cover, by hiding places it does cover.

For a real price, every route from the same area, to the same city, or both is hidden, and the
price is estimated from the routes that are left. Run: ./python.sh -m ml.uncovered
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ml.features import TruckHistory, clean_truck, distance_curve
from ml.geo import GAPS, ORIGIN_MILES, blend, centres, gap_group, nearby
from ml.models import MODELS, SEED, recent_weight
from ml.train import DATA, OUT, SPLITS, load_truck, scores

TEST_FROM = SPLITS["truck"][1]
HIDDEN = {"Pickup area hidden": (True, False), "Delivery city hidden": (False, True),
          "Both hidden": (True, True)}


def period(first: str, last: str, count: int) -> list:
    """Case, distance group, real price and estimate for prices in [first, last), from a model that saw only
    earlier dates."""
    x, rows, simple, curve, first_copy = load_truck(SPLITS["truck"][0])
    old = (rows["date"] < first).to_numpy()
    report = json.loads((OUT / "truck_xgboost.json").read_text())
    model = MODELS["xgboost"]("truck").fit(
        x[old], np.log(rows["rpm"].to_numpy()[old]) - simple[old], rounds=report["rounds"], threads=4,
        weight=recent_weight("truck", rows["date"][old]))
    truck = clean_truck(pd.read_csv(DATA / "truck.csv.gz"))
    diesel = pd.read_csv(DATA / "diesel.csv.gz", parse_dates=["date"]).dropna()
    history = TruckHistory(truck, diesel, curve)

    pick = truck[(truck["date"] >= first) & (truck["date"] < last)]
    pick = pick[~np.isnan(centres("origins", pick["origin"])[:, 0])]
    pick = pick.sample(min(count, len(pick)), random_state=SEED)
    weeks = np.random.default_rng(SEED).integers(1, 27, len(pick))
    out = []
    for row, ahead in zip(pick.itertuples(), weeks):
        cutoff = row.date - pd.Timedelta(weeks=int(ahead))
        past = truck[(truck["date"] <= cutoff) & (truck["date"] > cutoff - pd.Timedelta(weeks=52))]
        lanes = (past.groupby(["origin", "destination"])
                 .agg(region=("region", "last"), distance=("distance", "last"), n=("rpm", "size"))
                 .reset_index())
        lanes = lanes[(lanes["n"] >= 8) & ~np.isnan(centres("origins", lanes["origin"])[:, 0])]
        lanes["date"] = row.date
        values = history.features(lanes, np.full(len(lanes), ahead))
        gap = model.predict(values) + values["base"].to_numpy() - distance_curve(lanes["distance"], curve)
        near = nearby(lanes, centres("origins", [row.origin])[0],
                      centres("destinations", [row.destination])[0])
        for case, (no_origin, no_city) in HIDDEN.items():
            keep = np.ones(len(near), dtype=bool)
            if no_origin:
                keep &= (near["from_start"] > ORIGIN_MILES).to_numpy()
            if no_city:
                keep &= (near["destination"] != row.destination).to_numpy()
            if (keep & ~np.isnan(gap)).any():
                out.append((case, gap_group(near[keep]), row.rpm, float(np.exp(blend(near[keep], gap[keep], row.distance, curve)))))
    return out


def main() -> None:
    spans = [(f"{y}-01-01", f"{y + 1}-01-01", 500) for y in range(2020, 2025)]
    spans.append((TEST_FROM, "2100-01-01", 1200))
    with ProcessPoolExecutor(3) as pool:
        *past, test = pool.map(period, *zip(*spans))
    names = ["case", "gap", "real", "guess"]
    past, test = pd.DataFrame(sum(past, []), columns=names), pd.DataFrame(test, columns=names)
    past["miss"], test["miss"] = (np.log(t["real"] / t["guess"]) for t in (past, test))
    ranges = {g: np.quantile(past.loc[past["gap"] == g, "miss"], [0.1, 0.9]).tolist() for g in GAPS}
    held = [ranges[g][0] <= m <= ranges[g][1] for g, m in zip(test["gap"], test["miss"])]
    result = {"ranges": ranges,
              "range_test_pct": float(100 * np.mean(held)),
              "test": scores(test["real"].to_numpy(), test["guess"].to_numpy()),
              "gaps": {g: scores(t["real"].to_numpy(), t["guess"].to_numpy())
                       for g, t in ((g, test[test["gap"] == g]) for g in GAPS)},
              "cases": {c: scores(t["real"].to_numpy(), t["guess"].to_numpy())
                        for c, t in test.groupby("case")}}
    (OUT / "uncovered.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
