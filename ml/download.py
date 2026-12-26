"""Downloads the public data used for training into data/. Needs no key.

Run: .venv/bin/python -m ml.download
"""
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
SITE = "https://agtransport.usda.gov/resource"
PAGE = 50000
RAIL_YEARS = range(2021, 2025)
# The rail file has about 6,000 records a day. Eight fixed days from every month give an even,
# repeatable sample without downloading eight million rows. Going from two days to eight cut the
# average miss, see ml/compare.py. Scores use only the first two, so versions stay comparable.
RAIL_DAYS = (3, 7, 10, 14, 17, 21, 24, 28)
SCORED_RAIL_DAYS = (10, 24)
RAIL_COLUMNS = [
    "waybilldate", "numberofcarloads", "carownershipcatcode", "stbcartype",
    "tofc_cofcservicecode", "numoftofc_cofc", "hazardbulkboxcar", "stcc2",
    "stcc_2_description", "billedweightintons", "freightrevenue", "shortlinemiles",
    "numberofinterchanges", "originbea", "terminationbea", "typeofmoveimportexport",
]


def fetch(dataset: str, query: str) -> pd.DataFrame:
    for attempt in range(3):
        try:
            reply = httpx.get(f"{SITE}/{dataset}.csv", params={"$query": query}, timeout=120)
            reply.raise_for_status()
            return pd.read_csv(io.StringIO(reply.text), dtype=str)
        except httpx.HTTPError:
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def fetch_all(dataset: str, query: str) -> pd.DataFrame:
    """Reads every page. The query must have a stable order."""
    pages, offset = [], 0
    while True:
        page = fetch(dataset, f"{query} limit {PAGE} offset {offset}")
        pages.append(page)
        if len(page) < PAGE:
            return pd.concat(pages, ignore_index=True)
        offset += PAGE


def truck_year(year: int) -> pd.DataFrame:
    return fetch_all("acar-e3r8", (
        "select date, region, origin, destination, distance, commodity, weeklow, weekhigh, "
        f"midpoint, rpm, availability where date between '{year}-01-01T00:00:00' and "
        f"'{year}-12-31T23:59:59' order by :id"))


def rail_day(day: str) -> pd.DataFrame:
    return fetch_all("xve5-xb56", (
        f"select {', '.join(RAIL_COLUMNS)} where waybilldate = '{day}T00:00:00' "
        "and originbea != '000' and terminationbea != '000' "
        "and freightrevenue > 0 and shortlinemiles > 0 order by :id"))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    years = range(2000, pd.Timestamp.today().year + 1)
    days = [f"{y}-{m:02d}-{d:02d}" for y in RAIL_YEARS for m in range(1, 13) for d in RAIL_DAYS]
    with ThreadPoolExecutor(8) as pool:
        diesel = pool.submit(
            fetch_all, "x88w-atzp",
            "select date, diesel_price where region = 'US' order by date")
        truck = pool.map(truck_year, years)
        rail = pool.map(rail_day, days)
        tables = {
            "truck": pd.concat(truck, ignore_index=True),
            "rail": pd.concat(rail, ignore_index=True),
            "diesel": diesel.result(),
        }
    for name, table in tables.items():
        if table.empty:
            sys.exit(f"No rows for {name}: the source may have changed.")
        table.to_csv(DATA / f"{name}.csv.gz", index=False)
        print(f"{name}: {len(table):,} rows")


if __name__ == "__main__":
    main()
