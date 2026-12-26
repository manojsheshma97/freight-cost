"""Trains one model, tests it on later dates than it learned from, and saves it.

Run: .venv/bin/python -m ml.train truck catboost      (truck|rail, catboost|xgboost)
"""
import argparse
import json
import platform
from datetime import date as Date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from ml.download import SCORED_RAIL_DAYS
from ml.features import (HISTORY, MAX_WEEKS_AHEAD, TruckHistory, clean_truck, distance_curve,
                         history_group, rail_features, read_rail)
from ml.models import MODELS, SEED, recent_weight

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "models"
# Learn from dates before the first, tune on dates between them, test on the rest.
SPLITS = {"truck": ("2024-01-01", "2025-01-01"), "rail": ("2023-01-01", "2024-01-01")}
COPIES = 3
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


def summary(actual, guess, simple) -> dict:
    return {"model": scores(actual, guess), "simple": scores(actual, simple)}


def past_years(kind, library, x, rows, y, first_copy, until, rounds, threads):
    """Forecasts each of the last six years before the test from the years before it.
    One calm year alone would make the price range far too narrow."""
    first = pd.Timestamp(until).year - 6
    year = rows["date"].dt.year.to_numpy()
    misses, weeks, by_year = [], [], {}
    for now in range(first, first + 6):
        old, pick = year < now, (year == now) & first_copy
        model = MODELS[library](kind).fit(x[old], y[old], rounds=rounds, threads=threads,
                                          weight=recent_weight(kind, rows["date"][old]))
        guess = model.predict(x[pick])
        base = x["base"].to_numpy()[pick]
        misses.append(y[pick] - guess)
        weeks.append(x["weeks_ahead"].to_numpy()[pick])
        by_year[str(now)] = summary(rows["rpm"].to_numpy()[pick], np.exp(guess + base), np.exp(base))
    return np.concatenate(misses), np.concatenate(weeks), by_year


def error_slices(kind, rows, actual, guess, simple) -> dict:
    """Where the errors are: by month, by size and by route. Test dates only."""
    month = rows["date"].dt.strftime("%Y-%m").to_numpy()
    share = np.abs(guess - actual) / actual
    edges = [0, 0.05, 0.10, 0.20, 0.30, np.inf]
    names = ["Under 5%", "5% to 10%", "10% to 20%", "20% to 30%", "Over 30%"]
    out = {"by_month": {m: summary(actual[month == m], guess[month == m], simple[month == m])
                        for m in sorted(set(month))},
           "error_sizes": {n: float(100 * ((share >= a) & (share < b)).mean())
                           for n, a, b in zip(names, edges, edges[1:])},
           "guess_too_low_pct": float(100 * (guess < actual).mean())}
    if kind == "truck":
        table = pd.DataFrame({"origin": rows["origin"], "destination": rows["destination"],
                              "share": 100 * share}).reset_index(drop=True)
        routes = table.groupby(["origin", "destination"])["share"].agg(["median", "size"]).reset_index()
        routes = routes[routes["size"] >= 30].sort_values("median")
        part = lambda t: [{"origin": r.origin, "destination": r.destination,
                           "median_error_pct": round(float(r.median_), 1), "rows": int(r.size_)}
                          for r in t.rename(columns={"median": "median_", "size": "size_"}).itertuples()]
        out["best_routes"], out["worst_routes"] = part(routes.head(5)), part(routes.tail(5)[::-1])
    return out


def load_truck(split: str, copies: int = COPIES):
    rows = clean_truck(pd.read_csv(DATA / "truck.csv.gz"))
    diesel = pd.read_csv(DATA / "diesel.csv.gz", parse_dates=["date"]).dropna()
    early = rows[rows["date"] < split]
    curve = np.polyfit(np.log(early["distance"]), np.log(early["rpm"]), 2)
    history = TruckHistory(rows, diesel, curve)
    # Each price pretends to be forecast 1 to 26 weeks early, at several random distances, so
    # the model learns how much to trust older prices. Scores use only the first copy.
    random = np.random.default_rng(SEED)
    parts, first_copy = [], []
    for copy in range(copies):
        x = history.features(rows, random.integers(1, MAX_WEEKS_AHEAD + 1, len(rows)))
        ready = x["base"].notna().to_numpy()
        parts.append((x[ready], rows[ready]))
        first_copy.append(np.full(ready.sum(), copy == 0))
    x = pd.concat([p[0] for p in parts], ignore_index=True)
    rows = pd.concat([p[1] for p in parts], ignore_index=True)
    # What someone would guess without a model: this lane's average price over the last
    # eight weeks of data.
    return x, rows, x["base"].to_numpy(), curve, np.concatenate(first_copy)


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
    return x, rows, simple.to_numpy(), None, rows["date"].dt.day.isin(SCORED_RAIL_DAYS).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["truck", "rail"])
    parser.add_argument("library", choices=list(MODELS))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    tune_from, test_from = SPLITS[args.kind]
    x, rows, simple, curve, first_copy = (load_truck if args.kind == "truck" else load_rail)(tune_from)
    actual = rows["rpm"].to_numpy()
    base = x["base"].to_numpy()
    y = np.log(actual) - base
    date = rows["date"]
    learn = (date < tune_from).to_numpy()
    tune = ((date >= tune_from) & (date < test_from)).to_numpy() & first_copy
    test = (date >= test_from).to_numpy() & first_copy

    model = MODELS[args.library](args.kind).fit(
        x[learn], y[learn], x[tune], y[tune], threads=args.threads,
        weight=recent_weight(args.kind, date[learn]))
    log_guess = model.predict(x) + base
    guess = np.exp(log_guess)

    # 80% range from misses before the test period, then checked on the test period.
    miss = np.log(actual) - log_guess
    if args.kind == "truck":
        weeks = x["weeks_ahead"].to_numpy()
        old_miss, old_weeks, by_year = past_years(args.kind, args.library, x, rows, y, first_copy,
                                                  test_from, model.rounds, args.threads)
        ranges = {f"{a}-{b}": np.quantile(old_miss[(old_weeks >= a) & (old_weeks <= b)],
                                          [0.1, 0.9]).tolist() for a, b in WEEK_BANDS}
        band = [f"{a}-{b}" for w in weeks for a, b in WEEK_BANDS if a <= w <= b]
        limits = np.array([ranges[name] for name in band])
    else:
        # Areas with little history get their own range. Each year counts only the
        # shipments from the years before it.
        group = np.empty(len(rows), dtype=object)
        for pick, first in ((tune, tune_from), (test, test_from)):
            count = rows["lane"][pick].map(rows["lane"][(date < first).to_numpy()].value_counts()).fillna(0)
            group[pick] = [history_group(m, c) for m, c in zip(rows["mode"][pick], count)]
        ranges = {g: np.quantile(miss[tune & (group == g)], [0.1, 0.9]).tolist() for g in HISTORY}
        limits = np.array([ranges.get(g, (np.nan, np.nan)) for g in group])
    covered = ((miss >= limits[:, 0]) & (miss <= limits[:, 1]))[test].mean()

    result = {
        "kind": args.kind, "library": args.library, "rounds": int(model.rounds),
        "tune_from": tune_from, "test_from": test_from,
        "test_to": str(date.max().date()), "learn_rows": int((learn & (first_copy if args.kind == "truck" else True)).sum()),
        "all_rows": int(first_copy.sum() if args.kind == "truck" else len(rows)), "trained_on": str(Date.today()),
        "versions": {"python": platform.python_version(), args.library: version(args.library)},
        "settings": model.settings(),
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
        result["by_year"] = by_year
        result["curve"] = [float(v) for v in curve]
    else:
        result["by_history"] = {g: summary(actual[pick], guess[pick], np.exp(simple[pick]))
                                for g in HISTORY for pick in [test & (group == g)]}
        result["by_mode"] = {
            mode: {"model": scores(actual[pick], guess[pick]),
                   "simple": scores(actual[pick], np.exp(simple[pick]))}
            for mode in ["carload", "intermodal"]
            for pick in [test & (rows["mode"] == mode).to_numpy()]}

    result["slices"] = error_slices(args.kind, rows[test], actual[test], guess[test], np.exp(simple[test]))

    # Every test prediction, so anyone can recompute the scores. ml.export joins the two libraries.
    proof = rows[test][["date", "origin", "destination"]].assign(
        miles=rows["distance" if args.kind == "truck" else "miles"][test])
    if args.kind == "truck":
        proof["newest_price_used"] = proof["date"] - pd.to_timedelta(7 * weeks[test], unit="D")
    else:
        proof = proof.assign(goods=rows["commodity"][test], car_type=rows["car_type"][test])
    proof.assign(real_price=actual[test].round(3), no_model=np.exp(simple[test]).round(3),
                 **{args.library: guess[test].round(3)}).to_csv(
        DATA / f"proof_{args.kind}_{args.library}.csv", index=False)

    # The app's copy learns from every date, with the number of rounds chosen above.
    final = MODELS[args.library](args.kind).fit(x, y, rounds=result["rounds"], threads=args.threads,
                                              weight=recent_weight(args.kind, date))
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
