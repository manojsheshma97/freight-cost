"""Trains one model, tests it on later dates than it learned from, and saves it.

Run: .venv/bin/python -m ml.train truck catboost      (truck|rail, catboost|xgboost)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features import (MAX_WEEKS_AHEAD, TruckHistory, clean_truck, distance_curve,
                         rail_features, read_rail)
from ml.models import MODELS, SEED

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "models"
# Learn from dates before the first, tune on dates between them, test on the rest.
SPLITS = {"truck": ("2024-01-01", "2025-01-01"), "rail": ("2023-01-01", "2024-01-01")}
WEEK_BANDS = [(1, 4), (5, 13), (14, MAX_WEEKS_AHEAD)]


def scores(actual: np.ndarray, guess: np.ndarray) -> dict:
    error = np.abs(guess - actual)
    share = error / actual
    spread = ((actual - actual.mean()) ** 2).sum()
    return {
        "mean_error": float(error.mean()),
        "median_error_pct": float(100 * np.median(share)),
        "mean_error_pct": float(100 * share.mean()),
        "within_10_pct": float(100 * (share <= 0.10).mean()),
        "within_20_pct": float(100 * (share <= 0.20).mean()),
        "r2": float(1 - ((guess - actual) ** 2).sum() / spread),
        "rows": int(len(actual)),
    }


def past_misses(kind, library, x, y, date, until, rounds, threads):
    """Forecasts each of the last six years before the test from the years before it.
    One calm year alone would make the price range far too narrow."""
    first = pd.Timestamp(until).year - 6
    misses, weeks = [], []
    for year in range(first, first + 6):
        old, now = (date.dt.year < year).to_numpy(), (date.dt.year == year).to_numpy()
        model = MODELS[library](kind).fit(x[old], y[old], rounds=rounds, threads=threads)
        misses.append(y[now] - model.predict(x[now]))
        weeks.append(x["weeks_ahead"].to_numpy()[now])
    return np.concatenate(misses), np.concatenate(weeks)


def load_truck(split: str):
    rows = clean_truck(pd.read_csv(DATA / "truck.csv.gz"))
    diesel = pd.read_csv(DATA / "diesel.csv.gz", parse_dates=["date"]).dropna()
    early = rows[rows["date"] < split]
    curve = np.polyfit(np.log(early["distance"]), np.log(early["rpm"]), 2)
    history = TruckHistory(rows, diesel, curve)
    # Each row pretends to be forecast 1 to 26 weeks early, so the model learns how much
    # to trust older prices.
    weeks = np.random.default_rng(SEED).integers(1, MAX_WEEKS_AHEAD + 1, len(rows))
    x = history.features(rows, weeks)
    ready = x["base"].notna().to_numpy()
    x, rows = x[ready].reset_index(drop=True), rows[ready].reset_index(drop=True)
    # What someone would guess without a model: this lane's average price over the last
    # eight weeks of data.
    return x, rows, x["base"].to_numpy(), curve


def load_rail(split: str):
    rows = read_rail(DATA / "rail.csv.gz")
    x = rail_features(rows)
    early = rows[rows["date"] < split]
    log_price = np.log(early["rpm"])
    # What someone would guess without a model: the usual price for the same lane, goods
    # and car, or else for the same car and distance.
    lane = ["origin", "destination", "commodity", "car_type"]
    band = lambda f: np.floor(np.log2(f["miles"])).rename("band")
    by_lane = log_price.groupby([early[c] for c in lane]).median().rename("a")
    by_car = log_price.groupby([early["car_type"], band(early)]).median().rename("b")
    joined = rows.assign(band=band(rows)).join(by_lane, on=lane).join(by_car, on=["car_type", "band"])
    simple = joined["a"].fillna(joined["b"]).fillna(log_price.median())
    return x, rows, simple.to_numpy(), None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["truck", "rail"])
    parser.add_argument("library", choices=list(MODELS))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    tune_from, test_from = SPLITS[args.kind]
    x, rows, simple, curve = (load_truck if args.kind == "truck" else load_rail)(tune_from)
    actual = rows["rpm"].to_numpy()
    base = x["base"].to_numpy()
    y = np.log(actual) - base
    date = rows["date"]
    learn = (date < tune_from).to_numpy()
    tune = ((date >= tune_from) & (date < test_from)).to_numpy()
    test = (date >= test_from).to_numpy()

    model = MODELS[args.library](args.kind).fit(
        x[learn], y[learn], x[tune], y[tune], threads=args.threads)
    log_guess = model.predict(x) + base
    guess = np.exp(log_guess)

    # 80% range from misses before the test period, then checked on the test period.
    miss = np.log(actual) - log_guess
    if args.kind == "truck":
        weeks = x["weeks_ahead"].to_numpy()
        old_miss, old_weeks = past_misses(args.kind, args.library, x, y, date, test_from,
                                          model.rounds, args.threads)
        ranges = {f"{a}-{b}": np.quantile(old_miss[(old_weeks >= a) & (old_weeks <= b)],
                                          [0.1, 0.9]).tolist() for a, b in WEEK_BANDS}
        band = [f"{a}-{b}" for w in weeks for a, b in WEEK_BANDS if a <= w <= b]
        limits = np.array([ranges[name] for name in band])
    else:
        ranges = {m: np.quantile(miss[tune & (rows["mode"] == m).to_numpy()],
                                 [0.1, 0.9]).tolist() for m in ["carload", "intermodal"]}
        limits = np.array([ranges[m] for m in rows["mode"]])
    covered = ((miss >= limits[:, 0]) & (miss <= limits[:, 1]))[test].mean()

    result = {
        "kind": args.kind, "library": args.library, "rounds": int(model.rounds),
        "tune_from": tune_from, "test_from": test_from,
        "test_to": str(date.max().date()), "learn_rows": int(learn.sum()),
        "tune": scores(actual[tune], guess[tune]),
        "test": scores(actual[test], guess[test]),
        "simple_tune": scores(actual[tune], np.exp(simple[tune])),
        "simple_test": scores(actual[test], np.exp(simple[test])),
        "ranges": ranges, "range_test_pct": float(100 * covered),
        "importance": {k: round(float(v), 2) for k, v in sorted(
            model.importance().items(), key=lambda item: -item[1])},
    }
    if args.kind == "truck":
        result["by_weeks_ahead"] = {
            f"{a}-{b}": {"model": scores(actual[pick], guess[pick]),
                         "simple": scores(actual[pick], np.exp(simple[pick]))}
            for a, b in WEEK_BANDS
            for pick in [test & (weeks >= a) & (weeks <= b)]}
        result["curve"] = [float(v) for v in curve]
    else:
        result["by_mode"] = {
            mode: {"model": scores(actual[pick], guess[pick]),
                   "simple": scores(actual[pick], np.exp(simple[pick]))}
            for mode in ["carload", "intermodal"]
            for pick in [test & (rows["mode"] == mode).to_numpy()]}

    # The app's copy learns from every date, with the number of rounds chosen above.
    final = MODELS[args.library](args.kind).fit(x, y, rounds=result["rounds"], threads=args.threads)
    final.save(OUT / f"{args.kind}_{args.library}.{final.suffix}")
    (OUT / f"{args.kind}_{args.library}.json").write_text(json.dumps(result, indent=1))
    for name in ("tune", "simple_tune", "test", "simple_test"):
        print(args.kind, args.library, name, {k: round(v, 3) for k, v in result[name].items()})
    print(args.kind, args.library, "rounds", result["rounds"], "80% range covers",
          round(result["range_test_pct"], 1), result["importance"])
    for name, part in {**result.get("by_weeks_ahead", {}), **result.get("by_mode", {})}.items():
        print(" ", name, {k: round(v["median_error_pct"], 1) for k, v in part.items()},
              {k: round(v["mean_error"], 3) for k, v in part.items()})


if __name__ == "__main__":
    main()
