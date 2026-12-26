"""Builds the city and ZIP code list for the search box from US Census files (public domain).

Run: ./python.sh -m ml.places      (writes reference/places.csv.gz and reference/zips.csv.gz)
"""
import io
import json
import re
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ml.geo import air_miles

REFERENCE = Path(__file__).resolve().parent.parent / "reference"
MAPS = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_{}_national.zip"
PEOPLE = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/cities/totals/sub-est2024.csv"
ENDING = re.compile(r"( \(balance\)| CDP| city and borough| metropolitan government| metro government"
                    r"| consolidated government| unified government| urban county| municipality"
                    r"| city| town| village| borough| corporation)+$")
# Areas in the rail data that are named after a region, not a city.
REGIONS = {"058": (45.0, -84.7), "126": (35.5, -99.4)}


def read_map(name: str) -> pd.DataFrame:
    reply = httpx.get(MAPS.format(name), timeout=120)
    reply.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(reply.content))
    table = pd.read_csv(archive.open(archive.namelist()[0]), sep="\t", dtype=str)
    table.columns = table.columns.str.strip()
    table["lat"] = table["INTPTLAT"].astype(float).round(3)
    table["lon"] = table["INTPTLONG"].astype(float).round(3)
    return table


def main() -> None:
    reply = httpx.get(PEOPLE, timeout=120)
    reply.raise_for_status()
    people = pd.read_csv(io.BytesIO(reply.content), dtype=str, encoding="latin-1")
    people = people[people["SUMLEV"].isin(["162", "170", "172"])]
    count = (people.assign(id=people["STATE"] + people["PLACE"], n=people["POPESTIMATE2024"].astype(int))
             .groupby("id")["n"].max())

    towns = read_map("place")
    # Trucks and trains in this data stay in the lower 48 states.
    towns = towns[~towns["USPS"].isin(["AK", "HI", "PR"])]
    name = towns["NAME"].str.replace(ENDING, "", regex=True)
    # "Nashville-Davidson" and "Louisville/Jefferson County" are merged governments.
    merged = towns["NAME"].str.contains("government|urban county") | name.str.contains(r"[-/,].* County$")
    name = name.where(~merged, name.str.split(r"[-/,]").str[0])
    out = pd.DataFrame({"id": towns["GEOID"], "name": name, "state": towns["USPS"], "lat": towns["lat"],
                        "lon": towns["lon"], "people": towns["GEOID"].map(count).fillna(0).astype(int)})
    # The Census middle point of San Francisco is in the ocean, because the city owns islands there.
    out.loc[out["id"] == "0667000", ["lat", "lon"]] = 37.775, -122.419
    out = out.sort_values(["people", "name"], ascending=[False, True])

    codes = json.loads((REFERENCE / "rail_areas.json").read_text())
    spots = {}
    for code, label in codes.items():
        if code in REGIONS:
            spots[code] = REGIONS[code]
            continue
        if ", " not in label:
            continue  # Canada, Mexico and Puerto Rico
        city, state = label.rsplit(", ", 1)
        found = pd.DataFrame()
        # "Winston-Salem" is one city and "Dallas-Fort Worth" two, so try the longest name first.
        words = city.split("-")
        for size in range(len(words), 0, -1):
            found = out[(out["name"] == "-".join(words[:size])) & (out["state"] == state.split("-")[0])]
            if len(found):
                break
        if len(found):
            spots[code] = (float(found.iloc[0]["lat"]), float(found.iloc[0]["lon"]))
        else:
            print("No location for rail area", code, label)
    (REFERENCE / "rail_places.json").write_text(json.dumps(spots, separators=(",", ":")))

    zips = read_map("zcta")
    zips = zips[zips["lat"].between(24, 50) & zips["lon"].between(-125, -66)]
    # Each ZIP code shows its nearest town with at least 1,000 people.
    big = out[out["people"] >= 1000]
    spot = big[["lat", "lon"]].to_numpy()
    near = [int(np.argmin(air_miles(spot, p))) for p in zips[["lat", "lon"]].to_numpy()]
    zips = pd.DataFrame({"id": zips["GEOID"], "name": big["name"].to_numpy()[near],
                         "state": big["state"].to_numpy()[near], "lat": zips["lat"], "lon": zips["lon"]})
    out.to_csv(REFERENCE / "places.csv.gz", index=False)
    zips.to_csv(REFERENCE / "zips.csv.gz", index=False)
    print(len(out), "towns,", len(zips), "ZIP codes,", len(spots), "rail areas")


if __name__ == "__main__":
    main()
