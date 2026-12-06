import csv
import json

import pytest


@pytest.mark.parametrize("concept", ["on-stand", "remote"])
def test_reference_zone_in_each_service_phase(runs, concept):
    phases = {"connection", "initial_purging", "chill-down", "refueling",
              "final_purging", "disconnection"}
    path = runs[concept, "safety_aware"] / "safety_zone_events.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        events = [row for row in csv.DictReader(stream)
                  if row["active"] == "True" and row["kind"] == "hydrogen"]
    assert {row["phase"] for row in events} == phases
    for row in events:
        transfer = row["phase"] == "refueling"
        assert float(row["diameter_m"]) == (16 if transfer else 40)
        assert float(row["radius_m"]) == (8 if transfer else 20)
        assert len(json.loads(row["local_nodes"])) == (0 if transfer else 1)
        assert json.loads(row["affected_gates"]) == [row["centre_gate"]]
        assert json.loads(row["blocked_service_edges"]) == []
