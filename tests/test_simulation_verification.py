"""Check operational invariants in exported simulation results."""
from collections import defaultdict
import csv
import json
import pytest


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def no_overlaps(records, group_fields, start="start_min", end="end_min"):
    groups=defaultdict(list)
    for r in records:
        if r[start] and r[end]:
            groups[tuple(r[k] for k in group_fields)].append((float(r[start]),float(r[end])))
    for group,intervals in groups.items():
        last=-float("inf")
        for a,b in sorted(intervals):
            assert b >= a-1e-8, group
            assert a >= last-1e-7, (group,a,last)
            last=max(last,b)


def test_aircraft_chronology_departure_hold_and_energy_balance(runs):
    for directory in runs.values():
        aircraft=rows(directory/"aircraft_results.csv")
        for r in aircraft:
            if r["completed"] == "True":
                times=[float(r[k]) for k in ["ata_min","gate_assignment_min","gate_arrival_min",
                       "service_start_min","service_finish_min","gate_departure_min","atd_min"]]
                assert times == sorted(times), r["aircraft_key"]
                assert float(r["atd_min"]) >= float(r["etd_min"])-1e-7
                assert float(r["ground_time_min"]) == pytest.approx(times[-1]-times[0])
                assert float(r["departure_delay_min"]) == pytest.approx(max(0,times[-1]-float(r["etd_min"])))
            for carrier,unit in [("saf","kg"),("hydrogen","kg"),("electric","kwh")]:
                required=float(r[f"{carrier}_required_{unit}"])
                delivered=float(r[f"{carrier}_delivered_{unit}"])
                outstanding=float(r[f"{carrier}_outstanding_{unit}"])
                assert required == pytest.approx(delivered+outstanding,abs=1e-7)
                assert delivered >= -1e-7 and outstanding >= -1e-7
            assert float(r["electric_service_remaining_kwh"]) == pytest.approx(
                float(r["electric_outstanding_kwh"])-float(r["electric_waived_kwh"]),abs=1e-7)
        summary=rows(directory/"run_summary.csv")[0]
        assert int(summary["departures"]) == sum(r["completed"] == "True" for r in aircraft)
        assert int(summary["arrivals"]) == len(aircraft)
        assert int(summary["unfinished"])+int(summary["departures"]) == len(aircraft)


def test_actual_taxi_schedules_match_reserved_profiles_and_no_resource_overlap(runs):
    for directory in runs.values():
        no_overlaps(rows(directory/"movement_reservations.csv"),["resource_type","resource_id"])
        no_overlaps(rows(directory/"gate_presence.csv"),["gate_id"])
        for r in rows(directory/"taxi_legs.csv"):
            if r["completed"] == "True":
                assert float(r["actual_start_min"]) == pytest.approx(float(r["planned_departure_min"]))
                assert float(r["actual_end_min"])-float(r["actual_start_min"]) == pytest.approx(float(r["free_flow_min"]))
        gate_ids={r["gate_id"] for r in rows(directory/"gate_results.csv")}
        for r in rows(directory/"taxi_legs.csv"):
            assert not (set(r["path"].split(" -> ")[1:-1]) & gate_ids)


def test_parallel_join_and_hydrogen_sequential_order(runs):
    for directory in runs.values():
        for r in rows(directory/"turnaround_branches.csv"):
            if r["completed"] == "True":
                handling,energy,ready=(float(r[k]) for k in ["handling_end_min","energy_branch_end_min","ready_min"])
                assert ready == pytest.approx(max(handling,energy))
                assert float(r["energy_extension_observed_min"]) == pytest.approx(max(0,energy-handling))
                assert float(r["energy_branch_start_min"]) == pytest.approx(float(r["stairs_attached_min"]))
                assert float(r["handling_observed_min"]) == pytest.approx(float(r["critical_path_total_min"]))
        by_ac=defaultdict(list)
        for r in rows(directory/"safety_zone_events.csv"):
            assert r["kind"] != "electric"
            if r["active"] == "True":
                by_ac[r["aircraft_key"]].append(r["phase"])
        for phases in by_ac.values():
            order=["connection","initial_purging","chill-down","refueling","final_purging","disconnection"]
            # An unfinished turnaround can contain only a prefix of the phase sequence.
            assert [order.index(p) for p in phases] == sorted(order.index(p) for p in phases)


def test_remote_station_reserved_until_exit_and_no_two_visits_overlap(runs):
    for key in [("remote","random"),("remote","safety_aware")]:
        directory=runs[key]
        visits=rows(directory/"remote_stand_visits.csv")
        assert visits
        no_overlaps(visits,["stand_id"],"reserved_min","released_min")
        for r in visits:
            times=[float(r[k]) for k in ["reserved_min","home_departed_min","arrived_min",
                   "departed_min","released_min","home_return_min"] if r[k]]
            assert times == sorted(times)
            returns=[leg for leg in rows(directory/"taxi_legs.csv") if leg["aircraft_key"]==r["aircraft_key"] and leg["movement"]=="remote-h2-return"]
            assert len(returns)==1
            assert "H2_JUNCTION_E" in returns[0]["path"].split(" -> ")
        assert all(r["energy_type"] != "hydrogen" for r in rows(directory/"truck_missions.csv"))


def test_seed_reproduction_across_python_hash_seeds(runs,simulation_config,simulation_run):
    config=json.loads(json.dumps(simulation_config));config["simulation"]["duration_hours"]=24
    other=simulation_run("hash_seed_777",config,"on-stand","random",hash_seed="777")
    reference=runs["on-stand","random"]
    for name in ["aircraft_results.csv","energy_services.csv","gate_plan.csv","truck_missions.csv","taxi_legs.csv","run_summary.csv"]:
        assert rows(other/name) == rows(reference/name), name
