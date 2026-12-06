"""Record simulation events and export aircraft, gate and fleet metrics."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from .diagnostics import Diagnostics, packed


def keyed_rng(seed: int, *keys: object) -> random.Random:
    """Derive a repeatable random stream from the supplied identifiers."""
    payload = json.dumps([int(seed), *map(str, keys)], ensure_ascii=True).encode()

    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:16], "big"))


def number(value):
    """Convert a value to a finite float while preserving missing values."""
    if value is None:
        return None

    value = float(value)

    return value if math.isfinite(value) else None


def difference(end, start):
    """Return a valid elapsed duration between two timestamps."""
    end = number(end)
    start = number(start)

    if end is None or start is None:
        return None

    if end < start - 1e-8:
        raise ValueError(f"Invalid time order: {start} -> {end}")

    return max(0.0, end - start)


def observed_transfer(quantity, rate_per_min, start, end, horizon, *, profile=None):
    """Amount physically transferred by a cutoff, including an open transfer."""
    if start is None or (rate_per_min is None and profile is None):
        return 0.0

    elapsed = max(0.0, min(horizon, end if end is not None else horizon) - start)

    transferred = min(
        quantity, profile.delivered_kwh(elapsed) if profile is not None else rate_per_min * elapsed
    )

    if (
        end is not None
        and end <= horizon
        and math.isclose(transferred, quantity, rel_tol=1e-12, abs_tol=1e-10)
    ):
        return quantity

    return transferred


def union_minutes(intervals):
    """Elapsed time covered by intervals, without double counting overlaps."""
    end = None
    total = 0.0

    for start, stop in sorted(intervals):
        if stop < start - 1e-8:
            raise ValueError("Negative interval")

        total += max(0.0, stop - max(start, end if end is not None else start))

        end = max(stop, end if end is not None else stop)

    return total


def percentile(values, q):
    """Linear interpolation (equivalent to the usual type-7 quantile)."""
    values = sorted(values)

    if not values:
        return None

    index = (len(values) - 1) * q

    lo = math.floor(index)
    hi = math.ceil(index)

    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def write_csv(path, rows, fields):
    """Write result rows to a CSV file using a fixed column order."""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")

        writer.writeheader()
        writer.writerows(rows)


def summarize_parallel_turnaround(record, horizon, energy_services):
    """Clip the two branch intervals and measure their overlap and readiness extension."""

    def stop(end):
        return min(horizon, horizon if end is None else end)

    def elapsed(start, end):
        return 0.0 if start is None else max(0.0, stop(end) - start)

    def finished(end):
        return end is not None and end <= horizon

    hs = record["handling_start_min"]
    he = record["handling_end_min"]

    es = record["energy_branch_start_min"]
    ee = record["energy_branch_end_min"]

    ready = record["ready_min"]

    complete = finished(ready)

    limit = "incomplete"

    if complete:
        if math.isclose(he, ee, rel_tol=0.0, abs_tol=1e-8):
            limit = "both"

        else:
            limit = "energy" if ee > he else "ground_handling"

    overlap = 0.0 if (hs is None or es is None) else max(0.0, min(stop(he), stop(ee)) - max(hs, es))

    # Intersect transfer intervals with the handling branch.
    transfers = []

    if hs is not None:
        for service in energy_services:
            if (
                service["aircraft_key"] == record["aircraft_key"]
                and service["transfer_start_min"] is not None
            ):
                start = max(hs, service["transfer_start_min"])

                end = min(stop(he), stop(service["transfer_end_min"]))

                if end > start:
                    transfers.append((start, end))

    return dict(
        record,
        handling_completed=finished(he),
        energy_branch_completed=finished(ee),
        completed=complete,
        limiting_branch=limit,
        time_to_ready_min=(difference(ready, record["turnaround_start_min"]) if complete else None),
        handling_preparation_wait_observed_min=elapsed(record["turnaround_start_min"], hs),
        handling_observed_min=elapsed(hs, he),
        energy_branch_observed_min=elapsed(es, ee),
        parallel_overlap_observed_min=overlap,
        energy_transfer_overlap_observed_min=union_minutes(transfers),
        energy_extension_observed_min=(
            max(0.0, stop(ee) - he) if (finished(he) and es is not None) else 0.0
        ),
    )


class ResultRecorder(Diagnostics):
    """Record simulation events and export run-level results."""

    def __init__(self, environment, seed: int, scenario: str):
        """Initialize the result recorder."""
        super().__init__(environment)

        self.seed = int(seed)
        self.scenario = scenario

        self.aircraft = []

        self.events = []

        self.energy_services = []

        self.turnaround_branches = []

        self._last_interval = {}

    def register(self, aircraft):
        """Register a new aircraft in the results system."""
        aircraft.result_key = len(self.aircraft) + 1

        self.aircraft.append(aircraft)

    @contextmanager
    def interval(self, aircraft, category: str, label: str, context=None, branch=None):
        """Record the start and end of one aircraft activity or waiting interval."""
        branch = branch or getattr(aircraft, "_recording_branch", "main")

        event = dict(
            aircraft_key=aircraft.result_key,
            branch=branch,
            category=category,
            label=label,
            context=packed(context or {}),
            start_min=float(self.env.now()),
            end_min=None,
        )

        stream = (aircraft.result_key, branch)

        previous = self._last_interval.get(stream)

        if (
            category == "constraint_wait"
            and previous is not None
            and previous["end_min"] == event["start_min"]
            and all(previous[key] == event[key] for key in ("category", "label", "context"))
        ):
            event = previous

            event["end_min"] = None

        else:
            self.events.append(event)

        self._last_interval[stream] = event

        try:
            yield

        finally:
            event["end_min"] = float(self.env.now())

    def export(self, directory, config=None, input_files=(), precreated_demand=False):
        """Calculate all simulation KPIs and export the run results."""
        directory = Path(directory)

        if precreated_demand:
            if not directory.is_dir() or {p.name for p in directory.iterdir()} != {"demand"}:
                raise FileExistsError(f"Expected only newly generated demand in {directory}")
        else:
            directory.mkdir(parents=True, exist_ok=False)

        horizon = float(self.env.now())

        energy_rows = []

        for record in self.energy_services:
            start = record["transfer_start_min"]
            end = record["transfer_end_min"]

            delivered = observed_transfer(
                record["requested_quantity"],
                record["effective_rate_per_min"],
                start,
                end,
                horizon,
                profile=record.get("_charging_profile"),
            )

            elapsed = (
                0.0
                if start is None
                else max(0.0, min(horizon, end if end is not None else horizon) - start)
            )

            profile = record.get("_charging_profile")
            completed = end is not None and end <= horizon
            record["waived_at_cutoff_kwh"] = 0.0
            record["assumed_full_at_cutoff"] = False
            if profile is not None:
                physical_soc = profile.soc_at(elapsed)
                record["physical_soc_pct"] = 100 * physical_soc
                record["observed_soc_pct"] = 100 * (
                    profile.completion_soc if completed else physical_soc
                )
                record["observed_power_kw"] = (
                    profile.power_kw(elapsed) if start is not None else 0.0
                )
                record["assumed_full_at_cutoff"] = completed and profile.terminates_at_cutoff
                record["waived_at_cutoff_kwh"] = profile.waived_quantity_kwh if completed else 0.0
                record["unfilled_capacity_at_cutoff_kwh"] = (
                    profile.capacity_kwh * (1 - physical_soc)
                    if record["assumed_full_at_cutoff"]
                    else 0.0
                )
            record["remaining_service_quantity"] = max(
                0.0, record["requested_quantity"] - delivered - record["waived_at_cutoff_kwh"]
            )

            energy_rows.append(
                dict(
                    record,
                    delivered_observed_quantity=delivered,
                    outstanding_quantity=max(0.0, record["requested_quantity"] - delivered),
                    transfer_observed_min=elapsed,
                    transfer_completed=(end is not None and end <= horizon),
                    service_completed=(
                        record["service_end_min"] is not None
                        and record["service_end_min"] <= horizon
                    ),
                )
            )

        parallel_rows = [
            summarize_parallel_turnaround(record, horizon, energy_rows)
            for record in self.turnaround_branches
        ]

        parallel_by_aircraft = {row["aircraft_key"]: row for row in parallel_rows}

        events = []

        for raw in self.events:
            if raw["start_min"] > horizon:
                continue

            end = raw["end_min"]

            observed_end = min(horizon, end if end is not None else horizon)

            event = dict(
                raw,
                observed_end_min=observed_end,
                observed_duration_min=difference(observed_end, raw["start_min"]),
                completed=(end is not None and end <= horizon),
            )

            events.append(event)

        rows = []

        for aircraft in self.aircraft:
            def get(name):
                return number(getattr(aircraft, name, None))

            own = [event for event in events if event["aircraft_key"] == aircraft.result_key]

            def duration(category):
                # Merge intervals within each category before summing waits.
                return union_minutes(
                    (event["start_min"], event["observed_end_min"])
                    for event in own
                    if event["category"] == category
                )

            atd = get("atd")

            complete = atd is not None and atd <= horizon

            open_events = [event for event in own if not event["completed"]]

            gate = aircraft.assigned_gate

            row = dict(
                aircraft_key=aircraft.result_key,
                aircraft_id=str(aircraft.info.id),
                aircraft_type=aircraft.info.type,
                aircraft_model=aircraft.info.model,
                aircraft_code=aircraft.info.code,
                battery_capacity_kwh=aircraft.info.battery_max_capacity,
                initial_soc_pct=aircraft.initial_state_of_charge,
                observed_soc_pct=aircraft.current_state_of_charge,
                physical_soc_pct=aircraft.current_physical_state_of_charge,
                aircraft_max_c_rate=aircraft.info.max_charge_c_rate,
                fuel_type=aircraft.info.fuel_type,
                gate_id=(gate.gate_id if gate else None),
                planned_gate_id=getattr(aircraft, "planned_gate_id", None),
                gate_assignment_reason=getattr(aircraft, "gate_assignment_reason", None),
                schedule_index=getattr(aircraft, "schedule_index", None),
                eta_min=number(aircraft.info.eta),
                etd_min=number(aircraft.info.etd),
                ata_min=get("ata"),
                gate_assignment_min=get("gate_assignment_time"),
                gate_arrival_min=get("gate_arrival_time"),
                service_start_min=get("service_start_time"),
                service_finish_min=get("service_finish_time"),
                gate_departure_min=get("gate_departure_time"),
                atd_min=atd,
                completed=complete,
                status=(
                    "Departed"
                    if complete
                    else (
                        " | ".join(dict.fromkeys(event["label"] for event in open_events))
                        if open_events
                        else "Unfinished"
                    )
                ),
                ground_time_min=(difference(atd, get("ata")) if complete else None),
                gate_turnaround_min=difference(
                    get("gate_departure_time"), get("gate_arrival_time")
                ),
                service_window_min=difference(
                    get("service_finish_time"), get("service_start_time")
                ),
                ground_observed_min=difference(atd if complete else horizon, get("ata")),
                departure_delay_min=(max(0.0, atd - aircraft.info.etd) if complete else None),
                taxi_in_distance_m=get("taxi_in_distance_m"),
                taxi_out_distance_m=get("taxi_out_distance_m"),
                taxi_in_path=" -> ".join(aircraft.taxi_in_path),
                taxi_out_path=" -> ".join(aircraft.taxi_out_path),
            )

            for category in CATEGORIES:
                row[category + "_observed_min"] = duration(category)

            own_energy = [
                record for record in energy_rows if record["aircraft_key"] == aircraft.result_key
            ]

            for kind, unit in (("saf", "kg"), ("hydrogen", "kg"), ("electric", "kwh")):
                required = aircraft.energy_requirements[kind]

                delivered = sum(
                    record["delivered_observed_quantity"]
                    for record in own_energy
                    if record["energy_type"] == kind
                )

                row[f"{kind}_required_{unit}"] = required

                row[f"{kind}_delivered_{unit}"] = delivered

                row[f"{kind}_outstanding_{unit}"] = max(0.0, required - delivered)

            row["electric_waived_kwh"] = sum(e.get("waived_at_cutoff_kwh", 0.0) for e in own_energy)
            row["electric_service_remaining_kwh"] = max(
                0.0, row["electric_outstanding_kwh"] - row["electric_waived_kwh"]
            )

            row["sampled_deboarding_min"] = aircraft.service_durations.get("passenger_deboarding")

            row["sampled_boarding_min"] = aircraft.service_durations.get("passenger_boarding")

            row["sampled_service_durations_json"] = json.dumps(
                aircraft.service_durations, sort_keys=True
            )

            row["turnaround_mode"] = aircraft.turnaround_mode

            parallel = parallel_by_aircraft.get(aircraft.result_key, {})

            for field in PARALLEL_AIRCRAFT_FIELDS:
                row[field] = parallel.get(field)

            covered = union_minutes(
                (event["start_min"], event["observed_end_min"]) for event in own
            )

            row["unclassified_observed_min"] = max(0.0, row["ground_observed_min"] - covered)

            rows.append(row)

        gate_rows = []

        for gate in self.env.gates:
            assigned = [row for row in rows if row["gate_id"] == gate.gate_id]

            def intervals(field):
                # Clip open stand reservations to the observation horizon.
                return [
                    (
                        row[field],
                        (
                            row["gate_departure_min"]
                            if row["gate_departure_min"] is not None
                            else horizon
                        ),
                    )
                    for row in assigned
                    if row[field] is not None
                ]

            reservations = intervals("gate_assignment_min")

            if not gate.assignable:
                reservations = [
                    (
                        visit["reserved_min"],
                        (visit["released_min"] if visit["released_min"] is not None else horizon),
                    )
                    for visit in self.env.airport.remote_visits
                    if visit["stand_id"] == gate.gate_id
                ]

            stands = intervals("gate_arrival_min")

            reserved = union_minutes(reservations)
            stand_time = union_minutes(stands)

            gate_rows.append(
                dict(
                    gate_id=gate.gate_id,
                    gate_type=gate.type,
                    maximum_aircraft_code=gate.code,
                    assigned_aircraft=len(assigned),
                    service_completed=sum(
                        row["service_finish_min"] is not None for row in assigned
                    ),
                    gate_exits=sum(row["gate_departure_min"] is not None for row in assigned),
                    reserved_min=reserved,
                    reservation_pct=(100 * reserved / horizon if horizon else 0),
                    stand_window_min=stand_time,
                    stand_window_pct=(100 * stand_time / horizon if horizon else 0),
                    assignable=gate.assignable,
                    fixed_charger=gate.fixed_charger,
                    physical_occupied_min=(gate.occupancy_rate(horizon) * horizon),
                    physical_occupancy_pct=(100 * gate.occupancy_rate(horizon)),
                    reservation_overlap_min=max(
                        0.0, sum(end - start for start, end in reservations) - reserved
                    ),
                )
            )

        departed = [row for row in rows if row["completed"]]

        summary = dict(
            seed=self.seed,
            scenario=self.scenario,
            observation_end_min=horizon,
            arrivals=len(rows),
            departures=len(departed),
            unfinished=(len(rows) - len(departed)),
            delayed_departures=sum(row["departure_delay_min"] > 1e-8 for row in departed),
            throughput_per_hour=(len(departed) / (horizon / 60) if horizon else None),
            completed_fraction=(len(departed) / len(rows) if rows else None),
        )

        for metric in ("ground_time_min", "gate_turnaround_min", "departure_delay_min"):
            values = [row[metric] for row in departed if row[metric] is not None]

            summary[metric + "_mean"] = mean(values) if values else None

            summary[metric + "_p95"] = percentile(values, 0.95)

        summary["unclassified_observed_min"] = sum(row["unclassified_observed_min"] for row in rows)

        summary["parallel_turnarounds_started"] = len(parallel_rows)

        summary["parallel_turnarounds_completed"] = sum(row["completed"] for row in parallel_rows)

        for branch in ("energy", "ground_handling", "both"):
            summary[f"parallel_{branch}_limited"] = sum(
                row["limiting_branch"] == branch for row in parallel_rows
            )

        summary["parallel_energy_extension_observed_min_mean"] = (
            mean(row["energy_extension_observed_min"] for row in parallel_rows)
            if parallel_rows
            else None
        )

        summary["reservation_overlap_min"] = sum(
            row["reservation_overlap_min"] for row in gate_rows
        )

        for kind, unit in (("saf", "kg"), ("hydrogen", "kg"), ("electric", "kwh")):
            for metric in ("required", "delivered", "outstanding"):
                field = f"{kind}_{metric}_{unit}"

                summary[field] = sum(row[field] for row in rows)

        for field in ("electric_waived_kwh", "electric_service_remaining_kwh"):
            summary[field] = sum(row[field] for row in rows)

        for category in (
            "gate_wait",
            "schedule_wait",
            "constraint_wait",
            "remote_capacity_wait",
            "route_wait_in",
            "route_wait_out",
            "truck_queue_wait",
            "truck_travel_wait",
            "taxi_conflict_wait",
            "route_wait_remote",
        ):
            summary[category + "_observed_min_mean"] = (
                mean(row[category + "_observed_min"] for row in rows) if rows else None
            )

        summary.update(self.export_diagnostics(directory, events, horizon, config or {}))

        fleet = getattr(self.env, "fuel_truck_fleet", None)

        summary["on_stand_trucks_active"] = fleet is not None and self.scenario == "on-stand"

        summary["mobile_truck_fleet_active"] = fleet is not None

        if fleet is not None:
            summary.update(fleet.export(directory, horizon))

        if getattr(self.env, "gate_planner", None) is not None:
            summary.update(self.env.gate_planner.export(directory, horizon))

        summary.update(self.env.airport.surface.export(directory, horizon))

        write_csv(
            directory / "remote_stand_visits.csv",
            self.env.airport.remote_visits,
            [
                "aircraft_key",
                "home_gate",
                "stand_id",
                "reserved_min",
                "home_departed_min",
                "arrived_min",
                "departed_min",
                "released_min",
                "home_return_min",
            ],
        )

        presence = [
            dict(
                record,
                gate_id=gate.gate_id,
                observed_duration_min=max(
                    0.0,
                    min(horizon, (record["end_min"] if record["end_min"] is not None else horizon))
                    - record["start_min"],
                ),
            )
            for gate in self.env.gates
            for record in gate.physical_intervals
        ]

        write_csv(
            directory / "gate_presence.csv",
            presence,
            ["gate_id", "aircraft_key", "start_min", "end_min", "observed_duration_min"],
        )

        write_csv(directory / "aircraft_results.csv", rows, AIRCRAFT_FIELDS)

        write_csv(directory / "energy_services.csv", energy_rows, ENERGY_FIELDS)

        write_csv(directory / "turnaround_branches.csv", parallel_rows, PARALLEL_FIELDS)

        write_csv(directory / "activity_log.csv", events, EVENT_FIELDS)

        write_csv(directory / "gate_results.csv", gate_rows, GATE_FIELDS)

        write_csv(directory / "run_summary.csv", [summary], list(summary))

        manifest = dict(
            schema_version=19,
            seed=self.seed,
            scenario=self.scenario,
            turnaround_model=("parallel_aggregate_handling_and_energy_except_sequential_hydrogen"),
            handling_profiles_by_code=self.env.turnaround_config["parallel_handling_by_code"],
            handling_code_by_model=self.env.turnaround_config.get("handling_code_by_model", {}),
            hydrogen_handling_policy=(
                "sequential_fuel_with_parallel_ground_tasks_for_configured_codes"
                if self.env.turnaround_config.get("hydrogen_ground_tasks_by_code")
                else "sequential_passengers_by_aircraft_code_energy_phases_unchanged"
            ),
            hydrogen_ground_tasks_by_code=self.env.turnaround_config.get(
                "hydrogen_ground_tasks_by_code", {}
            ),
            hydrogen_passenger_profiles_by_code=self.env.turnaround_config[
                "hydrogen_passenger_by_code"
            ],
            hydrogen_phase_durations_min=self.env.airport.hydrogen_safety["phase_durations_min"],
            service_time_sampling=(
                "one_keyed_draw_per_aircraft_task; non_hydrogen_one_aggregate_critical_path; "
                "hydrogen_independent_ground_tasks_and_phase_overheads"
            ),
            service_time_assumptions=self.env.turnaround_config.get("duration_assumptions", {}),
            gate_duration_forecast="task_means_then_precedence_network; no_future_sample_access",
            electric_safety_zone_model=("none_user_modelling_assumption"),
            time_accounting=("activity elapsed time is a union; branch waits can overlap handling"),
            energy_service_model=(
                "linear_fuels_cpcv_current_cutoff_with_assumed_full_soc_and_physical_energy_accounting"
            ),
            hydrogen_mobile_delivery_policy=(
                "sequential_capacity_bounded_visits_full_safety_cycle_per_visit; "
                "follow_up_uses_current_workload_not_original_tractor_binding"
            ),
            service_modes=getattr(self.env, "service_modes", {}),
            truck_assignment_timing=getattr(fleet, "assignment_timing", "arrival"),
            truck_selection_rule=getattr(fleet, "selection_rule", "planned"),
            gate_assignment_policy=summary.get("gate_assignment_policy", "shortest_taxi"),
            gate_planning_model="clock_aligned_greedy_expected_turnaround_with_live_recovery",
            service_road_gate_score="phase_duration_times_disconnected_access_fraction_plus_predicted_truck_conflicts",
            hydrogen_on_stand_diameter_limits_m=self.env.airport.hydrogen_safety.get(
                "on_stand_diameter_limits_m", {}
            ),
            trailer_supply_model="finite_carrier_specific_pool_independent_refill_components",
            trailer_inventory_model="kg_balance_linear_supply_cycle_available_only_when_complete",
            truck_replenishment_policy=(
                "idle_half_empty_or_empty_or_insufficient_for_preassigned_request"
            ),
            truck_assignment_policy=(
                "rolling_horizon_resource_booking_at_landing_with_workload_fallback"
                if getattr(getattr(self.env, "gate_planner", None), "enabled", False)
                else "at_landing_fewest_unfinished_jobs_fixed_truck"
            ),
            truck_dispatch_policy="fifo_among_gate_assigned_jobs_for_each_truck",
            scheduled_departure_policy=(
                "ETD_is_runway_arrival_hold_at_gate_until_ETD_minus_unrestricted_taxi_time"
            ),
            on_stand_trucks_active=summary["on_stand_trucks_active"],
            mobile_truck_fleet_active=(fleet is not None),
            simulation_start_datetime=getattr(self.env, "start_time", None),
            observation_end_min=horizon,
            effective_config=(config or {}),
            python_version=platform.python_version(),
            packages={},
            inputs=[],
            source_sha256={},
        )

        for package in ("salabim", "networkx", "numpy", "pandas", "openpyxl"):
            try:
                manifest["packages"][package] = importlib.metadata.version(package)

            except importlib.metadata.PackageNotFoundError:
                manifest["packages"][package] = "unavailable"

        # Record input hashes for this run.
        for value in input_files:
            path = Path(value)

            manifest["inputs"].append(
                dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            )

        # Record the simulator source hashes alongside the input hashes.
        for path in Path(__file__).parent.glob("*.py"):
            manifest["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

        (directory / "run_metadata.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )

        return summary


CATEGORIES = (
    "gate_wait",
    "schedule_wait",
    "taxi_in",
    "taxi_out",
    "route_wait_in",
    "route_wait_out",
    "activity",
    "remote_travel",
    "constraint_wait",
    "remote_capacity_wait",
    "truck_queue_wait",
    "truck_travel_wait",
    "taxi_conflict_wait",
    "route_wait_remote",
)


PARALLEL_AIRCRAFT_FIELDS = [
    "handling_profile_code",
    "critical_path_total_min",
    "critical_path_expected_min",
    "handling_start_min",
    "stairs_attached_min",
    "handling_end_min",
    "energy_branch_start_min",
    "energy_branch_end_min",
    "ready_min",
    "limiting_branch",
    "energy_extension_observed_min",
    "parallel_overlap_observed_min",
    "energy_transfer_overlap_observed_min",
]


PARALLEL_FIELDS = (
    [
        "aircraft_key",
        "aircraft_id",
        "aircraft_type",
        "gate_id",
        "turnaround_start_min",
        "stairs_attach_min",
        "stairs_remove_min",
        "stairs_removal_start_min",
    ]
    + PARALLEL_AIRCRAFT_FIELDS
    + [
        "handling_completed",
        "energy_branch_completed",
        "completed",
        "time_to_ready_min",
        "handling_preparation_wait_observed_min",
        "handling_observed_min",
        "energy_branch_observed_min",
    ]
)


AIRCRAFT_FIELDS = (
    [
        "aircraft_key",
        "aircraft_id",
        "aircraft_type",
        "aircraft_code",
        "fuel_type",
        "gate_id",
        "eta_min",
        "etd_min",
        "ata_min",
        "gate_assignment_min",
        "gate_arrival_min",
        "service_start_min",
        "service_finish_min",
        "gate_departure_min",
        "atd_min",
        "completed",
        "status",
        "ground_time_min",
        "gate_turnaround_min",
        "service_window_min",
        "ground_observed_min",
        "departure_delay_min",
        "taxi_in_distance_m",
        "taxi_out_distance_m",
        "taxi_in_path",
        "taxi_out_path",
    ]
    + [category + "_observed_min" for category in CATEGORIES]
    + [
        "unclassified_observed_min",
        "sampled_deboarding_min",
        "sampled_boarding_min",
        "sampled_service_durations_json",
        "turnaround_mode",
    ]
    + PARALLEL_AIRCRAFT_FIELDS
    + [
        f"{kind}_{metric}_{unit}"
        for kind, unit in (("saf", "kg"), ("hydrogen", "kg"), ("electric", "kwh"))
        for metric in ("required", "delivered", "outstanding")
    ]
)


ENERGY_FIELDS = [
    "energy_service_id",
    "aircraft_key",
    "aircraft_id",
    "aircraft_type",
    "gate_id",
    "energy_type",
    "quantity_unit",
    "requested_quantity",
    "requested_min",
    "provider_id",
    "provider_type",
    "effective_rate_per_min",
    "planned_transfer_min",
    "transfer_label",
    "transfer_start_min",
    "transfer_end_min",
    "service_end_min",
    "delivered_observed_quantity",
    "outstanding_quantity",
    "transfer_observed_min",
    "transfer_completed",
    "service_completed",
]


EVENT_FIELDS = [
    "aircraft_key",
    "branch",
    "category",
    "label",
    "context",
    "start_min",
    "end_min",
    "observed_end_min",
    "observed_duration_min",
    "completed",
]


GATE_FIELDS = [
    "maximum_aircraft_code",
    "gate_id",
    "gate_type",
    "assigned_aircraft",
    "service_completed",
    "gate_exits",
    "assignable",
    "fixed_charger",
    "physical_occupied_min",
    "physical_occupancy_pct",
    "reserved_min",
    "reservation_pct",
    "stand_window_min",
    "stand_window_pct",
    "reservation_overlap_min",
]

AIRCRAFT_FIELDS += [
    "aircraft_model",
    "battery_capacity_kwh",
    "initial_soc_pct",
    "observed_soc_pct",
    "aircraft_max_c_rate",
    "physical_soc_pct",
    "electric_waived_kwh",
    "electric_service_remaining_kwh",
]
ENERGY_FIELDS += [
    "charging_model",
    "battery_capacity_kwh",
    "initial_soc_pct",
    "target_soc_pct",
    "transition_soc_pct",
    "aircraft_max_c_rate",
    "provider_power_kw",
    "plateau_power_kw",
    "constant_power_min",
    "taper_min",
    "average_rate_per_min",
    "observed_soc_pct",
    "observed_power_kw",
    "termination_c_rate",
    "cutoff_power_kw",
    "cutoff_soc_pct",
    "planned_delivered_kwh",
    "planned_waived_kwh",
    "physical_soc_pct",
    "waived_at_cutoff_kwh",
    "assumed_full_at_cutoff",
    "unfilled_capacity_at_cutoff_kwh",
    "remaining_service_quantity",
]

AIRCRAFT_FIELDS += ["planned_gate_id", "gate_assignment_reason", "schedule_index"]
