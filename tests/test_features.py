import numpy as np
import pandas as pd
import pytest

from ml.features import TruckHistory, WindowMean, clean_rail, clean_truck, day_number
from ml.geo import air_miles, blend, nearby, own_route


def truck_rows(prices, start="2023-01-03"):
    dates = pd.date_range(start, periods=len(prices), freq="7D")
    return pd.DataFrame({"date": dates, "region": "R", "origin": "O", "destination": "D",
                         "distance": 1000.0, "rpm": prices, "availability": 3.0})


DIESEL = pd.DataFrame({"date": pd.date_range("2021-01-04", periods=300, freq="7D"),
                       "diesel_price": 4.0})


def test_window_mean_includes_both_ends_and_keeps_keys_apart():
    table = WindowMean(np.array(["a", "a", "a", "b"]), np.array([1, 5, 9, 5]), np.array([1.0, 2, 3, 50]))
    first, last = np.array([1, 5, 6, 1, 1]), np.array([5, 9, 8, 9, 9])
    got = table.mean(np.array(["a", "a", "a", "b", "missing"]), first, last)
    np.testing.assert_allclose(got, [1.5, 2.5, np.nan, 50, np.nan])


@pytest.mark.parametrize("weeks", [1, 4, 26])
def test_features_never_use_prices_after_the_cutoff(weeks):
    calm = truck_rows([3.0] * 120)
    changed = calm.copy()
    target = 110
    changed.loc[changed.index > target - weeks, "rpm"] = 99.0
    row = calm.iloc[[target]]
    a, b = (TruckHistory(t, DIESEL, [0, 0, 1]).features(row, np.array([weeks])) for t in (calm, changed))
    pd.testing.assert_frame_equal(a, b)


def test_base_follows_the_lanes_recent_price():
    rows = truck_rows([3.0] * 120)
    x = TruckHistory(rows, DIESEL, [0, 0, 1]).features(rows.iloc[[119]], np.array([2]))
    assert np.exp(x["base"].iloc[0]) == pytest.approx(3.0)


def test_clean_truck_averages_crops_in_the_same_week():
    raw = pd.concat([truck_rows([2.0]), truck_rows([4.0]), truck_rows([np.nan])])
    out = clean_truck(raw)
    assert len(out) == 1 and out["rpm"].iloc[0] == 3.0


def test_clean_rail_prices_each_container_or_car():
    raw = pd.DataFrame({
        "waybilldate": "2024-01-10", "numberofcarloads": [2, 1, 1], "numoftofc_cofc": [0, 4, 0],
        "originbea": "064", "terminationbea": "160", "stbcartype": "41", "stcc2": "01",
        "carownershipcatcode": "P", "hazardbulkboxcar": [None, "H", None],
        "billedweightintons": [200, 40, 0], "freightrevenue": [8000, 4000, 500],
        "shortlinemiles": [1000, 1000, 20]})
    # Repeated, because the outer 0.1% of prices is trimmed.
    out = clean_rail(pd.concat([raw] * 5)).drop_duplicates().set_index("mode")
    assert len(out) == 2, "trips under 50 miles are dropped"
    assert out.loc["carload", "rpm"] == 4.0 and out.loc["carload", "tons_per_unit"] == 100
    assert out.loc["intermodal", "rpm"] == 1.0 and out.loc["intermodal", "hazard"] == "yes"


def test_day_number_counts_days():
    assert list(day_number(["1970-01-02", "1970-01-11"])) == [1, 10]


def test_nearer_routes_count_more_and_the_same_place_uses_its_own_route():
    lanes = pd.DataFrame({"origin": ["SALINAS-WATSONVILLE CALIFORNIA", "GEORGIA"], "destination": "CHICAGO"})
    chicago = (41.88, -87.63)
    near = nearby(lanes, (36.7, -121.6), chicago)
    assert own_route(near)["origin"] == "SALINAS-WATSONVILLE CALIFORNIA"
    assert np.exp(blend(near, np.log([4.0, 2.0]), 1000, [0, 0, 0])) == pytest.approx(4.0, rel=0.01)
    middle = nearby(lanes, (39.0, -100.0), chicago)
    assert own_route(middle) is None
    assert 2.0 < np.exp(blend(middle, np.log([4.0, 2.0]), 1000, [0, 0, 0])) < 4.0


def test_air_miles():
    assert air_miles((40.71, -74.01), (34.05, -118.24)) == pytest.approx(2446, abs=5)
