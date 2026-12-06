from datetime import datetime

import pytest

from simopt_airport_operations.energy_trucks import operating_windows, truck_operating_metrics


def test_clipped_busy_and_idle_states():
    origin = datetime(2050, 9, 11, 6)
    windows = operating_windows(origin, 1080)
    events = [
        dict(state="travel_out", start_min=0, end_min=200),
        dict(state="idle", start_min=200, end_min=272),
        dict(state="onsite_wait", start_min=272, end_min=350),
        dict(state="servicing", start_min=350, end_min=910),
        dict(state="idle", start_min=910, end_min=None),
    ]
    assert windows == [(180, 900)]
    assert truck_operating_metrics(events, windows) == dict(
        operating_window_observed_min=720, operating_window_idle_min=72,
        operating_window_busy_min=648, operating_window_utilization_pct=90,
    )


def test_partial_and_unobserved_windows():
    origin = datetime(2050, 9, 11, 20, 30)
    events = [dict(state="travel_out", start_min=0, end_min=15),
              dict(state="idle", start_min=15, end_min=None)]
    windows = operating_windows(origin, 800)
    assert windows == [(0, 30), (750, 800)]
    assert truck_operating_metrics(events, windows)["operating_window_utilization_pct"] == pytest.approx(18.75)
    assert truck_operating_metrics(events, [])["operating_window_utilization_pct"] is None
