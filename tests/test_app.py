import io
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import live, places, predict
from app.main import app

client = TestClient(app)
SANTA_MARIA, ATLANTA, CHICAGO, DENVER = "0669196", "1304000", "1714000", "0820000"
TRUCK = {"start": SANTA_MARIA, "end": ATLANTA, "date": str(predict.LAST_TRUCK_DATE + timedelta(days=21))}
RAIL = {"origin": "064", "destination": "160", "date": "2026-12-30", "mode": "intermodal",
        "commodity": "46", "car_type": "46", "owner": "T", "tons": 12, "carloads": 1}


def price(**change):
    return client.post("/api/truck", json={**TRUCK, **change})


def test_pages_and_options_load():
    assert "Freight Cost" in client.get("/").text and "How it works" in client.get("/developer").text
    assert client.get("/static/style.css").status_code == client.get("/static/shared.js").status_code == 200
    assert client.get("/static/index.html").status_code == 422
    assert client.get("/api/options").json()["rail_areas"]["064"].startswith("Chicago")


@pytest.mark.parametrize("text,first", [
    ("salinas", "Salinas, CA"), ("st louis", "St. Louis, MO"), ("ST. LOUIS, mo", "St. Louis, MO"),
    ("nyc", "New York, NY"), ("portland, maine", "Portland, ME"), ("93721", "93721, near Fresno, CA"),
    ("macon", "Macon, GA"), ("nashville", "Nashville, TN")])
def test_place_search(text, first):
    assert client.get("/api/places", params={"q": text}).json()[0]["label"] == first


@pytest.mark.parametrize("text", ["", "  ", "zzzz", "12", "%_'\"<"])
def test_place_search_without_a_match(text):
    assert client.get("/api/places", params={"q": text}).json() == []


def test_trip_finds_distance_and_areas():
    d = client.get("/api/trip", params={"start": SANTA_MARIA, "end": ATLANTA}).json()
    assert 2300 < d["miles"] < 2700 and d["covered"]
    assert predict.APP["rail_areas"][d["rail_to"]].startswith("Atlanta")
    assert d["map"].startswith("https://www.google.com/maps/dir/?api=1&origin=Santa+Maria%2C+CA")
    assert client.get("/api/trip", params={"start": "x", "end": ATLANTA}).status_code == 422


def test_covered_trip_shows_real_prices_and_a_link_to_check_them():
    d = price().json()
    assert d["covered"] and 0.5 < d["per_mile_low"] < d["per_mile"] < d["per_mile_high"] < 40
    assert d["total"] == pytest.approx(d["per_mile"] * d["miles"], rel=0.01)
    guess = d["no_model"]
    assert guess["to"] == str(predict.LAST_TRUCK_DATE) and guess["prices"][-1][0] == d["latest"]["date"]
    logs = [np.log(p) for _, p in guess["prices"]]
    assert guess["per_mile"] == pytest.approx(np.exp(np.mean(logs)), abs=0.01)
    assert guess["link"].startswith("https://agtransport.usda.gov/resource/acar-e3r8.json?") and "ATLANTA" in guess["link"]


def test_uncovered_trip_is_marked_and_has_a_wider_range():
    near, far = price().json(), price(start=CHICAGO, end=DENVER).json()
    width = lambda d: d["per_mile_high"] / d["per_mile_low"]
    assert not far["covered"] and "no_model" not in far and len(far["nearest"]) == 3
    assert width(far) > width(near)
    assert far["gap"] != "Under 300 miles" == price(start="0664224").json()["gap"], "Salinas is near Santa Maria"


def test_every_truck_route_gets_a_sensible_price():
    ends = {"NEW YORK": "3651000", "ATLANTA": ATLANTA}
    for start in (SANTA_MARIA, "4845384", "0446000", "1235000", "5380010", CHICAGO):
        for end in ends.values():
            assert 1 < price(start=start, end=end).json()["per_mile"] < 15


def test_equipment_scales_the_refrigerated_price():
    d = {e: price(equipment=e).json()["per_mile"] for e in ("reefer", "van", "flatbed")}
    assert d["van"] / d["reefer"] == pytest.approx(3.05 / 3.64, abs=0.01)
    assert d["flatbed"] / d["reefer"] == pytest.approx(3.52 / 3.64, abs=0.01)


@pytest.mark.parametrize("change", [{"start": "nowhere"}, {"end": SANTA_MARIA}, {"miles": 50}, {"miles": 9000},
                                    {"equipment": "boat"}])
def test_bad_truck_requests_are_refused(change):
    assert price(**change).status_code == 422


@pytest.mark.parametrize("days,status", [(0, 200), (26 * 7, 200), (-1, 422), (26 * 7 + 1, 422)])
def test_truck_date_limits(days, status):
    body = {**TRUCK, "date": str(predict.LAST_TRUCK_DATE + timedelta(days=days))}
    assert client.post("/api/truck", json=body).status_code == status


def test_rail_price_scales_with_containers_and_uses_known_miles():
    one = client.post("/api/rail", json=RAIL).json()
    assert one["miles"] == predict.APP["rail_miles"]["064>160"][0] and one["similar"] > 100
    assert 0.2 < one["per_mile"] < 3
    three = client.post("/api/rail", json={**RAIL, "carloads": 3}).json()
    assert three["total"] == pytest.approx(three["per_mile"] * three["miles"] * 3, rel=0.01)


@pytest.mark.parametrize("change", [
    {"tons": 31}, {"tons": 0}, {"origin": "999"}, {"commodity": "xx"}, {"miles": 20},
    {"mode": "air"}, {"carloads": 0}, {"tons": None}])
def test_bad_rail_requests_are_refused(change):
    assert client.post("/api/rail", json={**RAIL, **change}).status_code == 422


def test_rail_error_and_range_depend_on_past_shipments():
    many = client.post("/api/rail", json=RAIL).json()
    few = client.post("/api/rail", json={**RAIL, "origin": "003", "destination": "012", "miles": 440}).json()
    assert few["similar"] < 20 and not few["covered"] and many["covered"]
    assert few["typical_error_pct"] > many["typical_error_pct"]
    ranges = predict.RAIL[0]["report"]["ranges"]
    for d, group in ((few, "Under 20 past shipments"), (many, "intermodal, 500 or more past shipments")):
        low, high = ranges[group]
        assert d["total_high"] / d["total_low"] == pytest.approx(math.exp(high - low), rel=0.01)


def test_ltl_bands_at_their_edges():
    d = client.post("/api/ltl", json={"miles": 300, "pounds": 149}).json()
    assert d["by_weight"] == {"band": "Under 150 lb", "quote": 440}
    assert d["by_distance"] == {"band": "300 to 599 miles", "quote": 384}
    assert (d["total_low"], d["total_high"]) == (384, 440)
    assert client.post("/api/ltl", json={"miles": 0, "pounds": 5}).status_code == 422


def test_developer_report_and_health():
    d = client.get("/api/developer").json()
    for kind, models in d["models"].items():
        assert models[0]["tune"]["mean_error"] == min(m["tune"]["mean_error"] for m in models)
        for m in models:
            assert m["test"]["mean_error"] < m["simple_test"]["mean_error"]
    assert len(d["data"]) == 3 and d["experiments"]["truck"] and d["experiments"]["rail"] and d["files"]
    assert client.get("/api/health").json()["missing_models"] == []


@pytest.mark.parametrize("kind", ["truck", "rail"])
def test_downloaded_predictions_give_the_reported_scores(kind):
    table = pd.read_csv(io.StringIO(client.get(f"/api/proof/{kind}.csv").text))
    models = client.get("/api/developer").json()["models"][kind]
    wanted = {"no_model": models[0]["simple_test"], **{m["library"]: m["test"] for m in models}}
    for column, report in wanted.items():
        miss = (table[column] - table["real_price"]).abs() / table["real_price"]
        assert 100 * miss.median() == pytest.approx(report["median_error_pct"], abs=0.05)
        assert len(table) == report["rows"]


def test_one_broken_library_does_not_stop_the_app(monkeypatch):
    class Broken:
        suffix = "x"
        def __init__(self, kind): pass
        def load(self, path): raise OSError("cannot start")
    monkeypatch.setitem(predict.MODELS, "xgboost", Broken)
    assert [m["library"] for m in predict.load_models("truck")] == ["catboost"]


def test_model_files_fit_on_github():
    assert all(f.stat().st_size < 50_000_000 for f in predict.FOLDER.iterdir())


class Reply:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


GOOD = {"price_usd": 2394.46, "currency": "USD", "transit_days": 1, "quote_tier": "firm",
        "booking_url": "https://www.wearewarp.com/q/1"}


def ask_live(monkeypatch, reply, **change):
    sent = []

    def post(url, **options):
        sent.append(options["json"])
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(live.httpx, "post", post)
    query = {"start": "15222", "end": ATLANTA, "date": "2020-01-01", **change}
    return [client.get("/api/live", params=query) for _ in range(2)], sent


def test_live_quote_is_kept_and_never_asks_for_a_past_date(monkeypatch):
    monkeypatch.setattr(live, "kept", {})
    (first, second), sent = ask_live(monkeypatch, Reply(200, GOOD))
    assert first.json() == second.json() and first.json()["total"] == 2394 and first.json()["firm"]
    assert len(sent) == 1, "the second answer comes from memory"
    assert sent[0]["origin_zip"] == "15222" and sent[0]["destination_zip"].startswith("303")
    assert sent[0]["pickup_date"] > str(date.today())


@pytest.mark.parametrize("reply,words", [
    (live.httpx.ConnectError("offline"), "could not be reached"), (Reply(429, {}), "limit"),
    (Reply(200, None), "no live quote"), (Reply(422, GOOD), "no live quote"),
    (Reply(200, {**GOOD, "price_usd": None}), "no live quote"), (Reply(200, []), "no live quote")])
def test_live_quote_problems_are_explained(monkeypatch, reply, words):
    monkeypatch.setattr(live, "kept", {})
    (answer, _), _ = ask_live(monkeypatch, reply)
    assert answer.status_code == 503 and words in answer.json()["detail"]


def test_live_quote_link_must_go_to_warp(monkeypatch):
    monkeypatch.setattr(live, "kept", {})
    (answer, _), _ = ask_live(monkeypatch, Reply(200, {**GOOD, "booking_url": "javascript:alert(1)"}))
    assert answer.json()["link"] == live.SITE


def test_city_zip_codes():
    assert places.zip_code("93721") == "93721" and places.zip_code(CHICAGO).startswith("606")
