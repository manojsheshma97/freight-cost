"""Searches US cities, towns and ZIP codes. The list is in this project, so searching sends
nothing over the internet."""
import json
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from ml.geo import ROAD_FACTOR, air_miles

REFERENCE = Path(__file__).resolve().parent.parent / "reference"
STATES = dict(pair.split(":") for pair in (
    "AL:alabama,AZ:arizona,AR:arkansas,CA:california,CO:colorado,CT:connecticut,DE:delaware,"
    "DC:district of columbia,FL:florida,GA:georgia,ID:idaho,IL:illinois,IN:indiana,IA:iowa,KS:kansas,"
    "KY:kentucky,LA:louisiana,ME:maine,MD:maryland,MA:massachusetts,MI:michigan,MN:minnesota,"
    "MS:mississippi,MO:missouri,MT:montana,NE:nebraska,NV:nevada,NH:new hampshire,NJ:new jersey,"
    "NM:new mexico,NY:new york,NC:north carolina,ND:north dakota,OH:ohio,OK:oklahoma,OR:oregon,"
    "PA:pennsylvania,RI:rhode island,SC:south carolina,SD:south dakota,TN:tennessee,TX:texas,UT:utah,"
    "VT:vermont,VA:virginia,WA:washington,WV:west virginia,WI:wisconsin,WY:wyoming").split(","))
SHORT = {"st": "saint", "ste": "sainte", "ft": "fort", "mt": "mount"}
NICKNAMES = {"nyc": "new york", "new york city": "new york", "la": "los angeles", "sf": "san francisco",
             "philly": "philadelphia", "vegas": "las vegas", "dc": "washington"}


def simple(text: str) -> str:
    """Lower case letters and digits only, with St, Ft and Mt written out."""
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'", "")).split()
    return " ".join(SHORT.get(w, w) for w in words)


TOWNS = pd.read_csv(REFERENCE / "places.csv.gz", dtype={"id": str}, keep_default_na=False)
ZIPS = pd.read_csv(REFERENCE / "zips.csv.gz", dtype={"id": str}, keep_default_na=False)
NAMES = [simple(n) for n in TOWNS["name"]]  # biggest town first
FULL = [(f"{n} {s.lower()}", f"{n} {STATES[s]}") for n, s in zip(NAMES, TOWNS["state"])]
TOWN_ROW = {id_: i for i, id_ in enumerate(TOWNS["id"])}
ZIP_ROW = {id_: i for i, id_ in enumerate(ZIPS["id"])}

RAIL_CODES, RAIL_SPOTS = zip(*json.loads((REFERENCE / "rail_places.json").read_text()).items())
RAIL_SPOTS = np.array(RAIL_SPOTS)


def find(place_id: str) -> Optional[dict]:
    if place_id in ZIP_ROW:
        row = ZIPS.iloc[ZIP_ROW[place_id]]
        label = f"{place_id}, near {row['name']}, {row['state']}"
    elif place_id in TOWN_ROW:
        row = TOWNS.iloc[TOWN_ROW[place_id]]
        label = f"{row['name']}, {row['state']}"
    else:
        return None
    return {"id": place_id, "label": label, "spot": (float(row["lat"]), float(row["lon"]))}


def search(text: str, limit: int = 8) -> List[dict]:
    query = simple(text)
    if not query:
        return []
    if query[0].isdigit():
        code = query.split()[0][:5]
        hits = [z for z in ZIPS["id"] if z.startswith(code)][:limit] if len(code) >= 3 else []
        return [{k: find(z)[k] for k in ("id", "label")} for z in hits]
    nickname = NICKNAMES.get(query)
    exact, starts = [], []
    for i, name in enumerate(NAMES):
        if name == query or name == nickname or query in FULL[i]:
            exact.append(i)
        elif FULL[i][0].startswith(query) or FULL[i][1].startswith(query):
            starts.append(i)
    return [{k: find(TOWNS["id"][i])[k] for k in ("id", "label")} for i in (exact + starts)[:limit]]


def zip_code(place_id: str) -> str:
    """The place's own ZIP code, or the one nearest the middle of town."""
    if place_id in ZIP_ROW:
        return place_id
    return ZIPS["id"][int(np.argmin(air_miles(ZIPS[["lat", "lon"]].to_numpy(), find(place_id)["spot"])))]


def road_miles(start, end) -> int:
    """Estimated road miles, to the nearest ten."""
    return int(round(float(air_miles(start, end)) * ROAD_FACTOR, -1))


def rail_area(spot, used) -> str:
    """Code of the rail area whose main city is nearest."""
    distance = air_miles(RAIL_SPOTS, spot)
    return next(RAIL_CODES[i] for i in np.argsort(distance) if RAIL_CODES[i] in used)
