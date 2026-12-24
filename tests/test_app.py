from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app import predict
from app.main import app

client = TestClient(app)
LANE = predict.APP["truck_lanes"][0]
TRUCK = {"origin": LANE["origin"], "destination": LANE["destination"],
         "date": str(predict.LAST_TRUCK_DATE + timedelta(days=21))}
RAIL = {"origin": "064", "destination": "160", "date": "2026-12-30", "mode": "intermodal",
        "commodity": "46", "car_type": "46", "owner": "T", "tons": 12, "carloads": 1}


def test_page_and_options_load():
    assert "Freight Cost" in client.get("/").text
    data = client.get("/api/options").json()
    assert data["truck_lanes"] and data["rail_areas"]["064"].startswith("Chicago")
    assert set(data["origin_names"]) == {lane["origin"] for lane in data["truck_lanes"]}


def test_every_truck_lane_gets_a_sensible_price():
    for lane in predict.APP["truck_lanes"]:
        d = predict.truck(lane["origin"], lane["destination"], predict.LAST_TRUCK_DATE + timedelta(weeks=8))
        assert 0.5 < d["per_mile_low"] < d["per_mile"] < d["per_mile_high"] < 40
        assert d["total"] == pytest.approx(d["per_mile"] * lane["miles"], rel=0.01)


@pytest.mark.parametrize("days,status", [(0, 200), (26 * 7, 200), (-1, 422), (26 * 7 + 1, 422)])
def test_truck_date_limits(days, status):
    body = {**TRUCK, "date": str(predict.LAST_TRUCK_DATE + timedelta(days=days))}
    assert client.post("/api/truck", json=body).status_code == status


def test_unknown_truck_lane_is_refused():
    r = client.post("/api/truck", json={**TRUCK, "destination": "NOWHERE"})
    assert r.status_code == 422 and "route" in r.json()["detail"]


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


def test_ltl_bands_at_their_edges():
    d = client.post("/api/ltl", json={"miles": 300, "pounds": 149}).json()
    assert d["by_weight"] == {"band": "Under 150 lb", "quote": 440}
    assert d["by_distance"] == {"band": "300 to 599 miles", "quote": 384}
    assert (d["total_low"], d["total_high"]) == (384, 440)
    assert client.post("/api/ltl", json={"miles": 0, "pounds": 5}).status_code == 422


def test_accuracy_reports_the_no_model_guess_too():
    for models in client.get("/api/accuracy").json().values():
        for m in models:
            assert m["test"]["mean_error"] < m["simple_test"]["mean_error"]


def test_one_broken_library_does_not_stop_the_app(monkeypatch):
    class Broken:
        suffix = "x"
        def __init__(self, kind): pass
        def load(self, path): raise OSError("cannot start")
    monkeypatch.setitem(predict.MODELS, "xgboost", Broken)
    assert [m["library"] for m in predict.load_models("truck")] == ["catboost"]


def test_model_files_fit_on_github():
    assert all(f.stat().st_size < 50_000_000 for f in predict.FOLDER.iterdir())
