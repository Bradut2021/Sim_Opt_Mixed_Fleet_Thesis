"""Record gate decisions, queue lengths and safety restrictions."""

from __future__ import annotations

import json
from .service_policy import service_scenario
from collections import defaultdict


def packed(value):
    """Serialize nested diagnostic data into a stable JSON representation."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def queue_history(intervals, horizon):
    """Combine simultaneous queue changes into one step."""
    delta = defaultdict(int, {0.0: 0, float(horizon): 0})

    for start, end in intervals:
        start = max(0.0, start)
        end = min(horizon, end)

        if end > start:
            delta[start] += 1

            if end < horizon:
                delta[end] -= 1

    size = 0
    area = 0.0
    nonempty = 0.0
    previous = 0.0
    maximum = 0
    points = []

    for time in sorted(delta):
        area += size * (time - previous)

        nonempty += time - previous if size else 0

        # Combine all queue changes at the same timestamp.
        size += delta[time]

        maximum = max(maximum, size)

        points.append(dict(time_min=time, queue_length=size))

        previous = time

    return points, dict(
        mean_queue_length=(area / horizon if horizon else None),
        maximum_queue_length=maximum,
        queued_aircraft_min=area,
        nonempty_min=nonempty,
    )


class Diagnostics:
    """Collect and export diagnostic events and queue statistics."""

    def __init__(self, environment):
        """Initialize diagnostic event stores."""
        self.env = environment

        self.zone_events = []
        self.active_zones = {}

        self.gate_decisions = []

        self._decisions = {}

    def active_zone_ids(self, gates=None):
        """Return active safety-zone IDs affecting the requested gates."""
        ids = None if gates is None else {gate.gate_id for gate in gates}

        return sorted(
            zone["zone_id"]
            for zone in self.active_zones.values()
            if (ids is None or ids.intersection(zone["affected_gates"]))
        )

    def gate_snapshot(self, gate):
        """Capture the current operational and safety state of one gate."""

        def owner(name):
            aircraft = getattr(gate, name, None)

            return getattr(aircraft, "result_key", None)

        return dict(
            gate_id=gate.gate_id,
            occupied=bool(getattr(gate, "occupied", False)),
            physically_occupied=(getattr(gate, "_occupied_since", None) is not None),
            aircraft_key=owner("current_aircraft"),
            h2_clearance_owner_key=owner("h2_clearance_owner"),
            h2_reservation_owner_key=owner("h2_reservation_owner"),
            h2_phase=getattr(gate, "h2_safety_phase", None),
            electric_owner_ids=sorted(map(str, getattr(gate, "electric_safety_owners", []))),
        )

    def wait_context(self, aircraft, gates=None):
        """Return safety and gate information relevant to an aircraft wait."""
        gates = list(
            gates
            if gates is not None
            else ([aircraft.assigned_gate] if aircraft.assigned_gate else [])
        )

        states = []

        for gate in gates:
            states.append(
                dict(
                    self.gate_snapshot(gate),
                    active_operations=(gate.active_operations),
                    active_refueling=(gate.active_refueling),
                )
            )

        return dict(zone_ids=self.active_zone_ids(gates), gate_states=states)

    def zone_transition(
        self,
        aircraft,
        kind,
        phase,
        centre_gate,
        radius_m,
        affected_gates,
        reserved_gates=(),
        blocked_nodes=None,
        active=True,
        blocked_service_nodes=(),
        blocked_service_edges=(),
        service_centre=None,
    ):
        """Record a safety-zone phase transition."""
        key = (aircraft.result_key, kind)

        old = self.active_zones.pop(key, None)

        if old is not None:
            old["end_min"] = float(self.env.now())

        zone_id = old["zone_id"] if old else len(self.zone_events) + 1

        network = getattr(getattr(self.env, "airport", None), "network", None)

        nodes = sorted(
            {
                node
                for gate in affected_gates
                for node in (gate.network_node, gate.entry_node, gate.exit_node)
                if (network is None or node in network)
            }
        )

        if blocked_nodes is not None:
            nodes = sorted(blocked_nodes)

        event = dict(
            zone_id=zone_id,
            aircraft_key=aircraft.result_key,
            kind=kind,
            phase=phase,
            centre_gate=centre_gate.gate_id,
            radius_m=radius_m,
            diameter_m=2 * radius_m,
            active=active,
            affected_gates=sorted(gate.gate_id for gate in affected_gates),
            reserved_gates=sorted(gate.gate_id for gate in reserved_gates),
            local_nodes=nodes,
            blocked_service_nodes=sorted(blocked_service_nodes),
            blocked_service_edges=sorted(blocked_service_edges),
            service_centre_x_m=service_centre[0] if service_centre is not None else None,
            service_centre_y_m=service_centre[1] if service_centre is not None else None,
            start_min=float(self.env.now()),
            end_min=None,
        )

        self.zone_events.append(event)
        self.active_zones[key] = event

    def end_zone(self, aircraft, kind):
        """Close the current safety-zone cycle."""
        old = self.active_zones.pop((aircraft.result_key, kind), None)

        if old is not None:
            old["end_min"] = float(self.env.now())

    def record_gate_decision(
        self, aircraft, candidates, selected_gate=None, trigger="arrival", dispatch_gate=None
    ):
        """Record candidate gates and combine repeated identical evaluations."""
        selected = selected_gate.gate_id if selected_gate else None

        signature = packed([candidates, selected])

        key = (aircraft.result_key, trigger, dispatch_gate)

        if self._decisions.get(key) == signature:
            return

        self._decisions[key] = signature

        decision_id = len(self.gate_decisions) + 1

        for candidate in candidates:
            self.gate_decisions.append(
                dict(
                    decision_id=decision_id,
                    time_min=float(self.env.now()),
                    aircraft_key=aircraft.result_key,
                    aircraft_type=aircraft.info.type,
                    trigger=trigger,
                    dispatch_gate=dispatch_gate,
                    selected_gate=selected,
                    selected=(candidate["gate_id"] == selected),
                    **candidate,
                )
            )

    def export_diagnostics(self, directory, events, horizon, config):
        """Export all recorded diagnostic data and calculate diagnostic KPIs."""
        from .results import union_minutes, write_csv

        def output(name, rows, fields):
            serial = [
                {
                    key: (packed(value) if isinstance(value, (list, dict)) else value)
                    for key, value in row.items()
                }
                for row in rows
            ]

            write_csv(directory / name, serial, fields)

        def observed(rows):
            result = []

            for row in rows:
                if row["start_min"] > horizon:
                    continue

                end = row["end_min"]

                # Clip open intervals to the observation horizon.
                stop = min(horizon, horizon if end is None else end)

                result.append(
                    dict(
                        row,
                        observed_end_min=stop,
                        observed_duration_min=max(0.0, stop - row["start_min"]),
                        completed=(end is not None and end <= horizon),
                    )
                )

            return result

        zones = observed(self.zone_events)

        output("safety_zone_events.csv", zones, ZONE_FIELDS)

        output("gate_decisions.csv", self.gate_decisions, DECISION_FIELDS)

        summaries = []

        queue_specs = [
            ("gate_admission", "gate_wait", None),
            ("taxi_reservations", "taxi_conflict_wait", None),
            ("remote_route", "route_wait_remote", None),
            ("remote_h2", "remote_capacity_wait", "Waiting for remote H2 station"),
            ("remote_electric", "remote_capacity_wait", "Waiting for remote electric station"),
        ]

        if getattr(self.env, "fuel_truck_fleet", None) is not None:
            queue_specs += [
                (f"truck_{kind}", "truck_queue_wait", f"Waiting for {kind} truck")
                for kind in ("saf", "hydrogen", "electric")
            ]

        for name, category, label in queue_specs:
            own = [
                event
                for event in events
                if (event["category"] == category and (label is None or event["label"] == label))
            ]

            intervals = [(event["start_min"], event["observed_end_min"]) for event in own]

            _, stats = queue_history(intervals, horizon)

            summaries.append(dict(queue=name, **stats))

        facilities = []

        remote = config.get("remote_service", {})

        for name, label, capacity_key in (
            ("remote_h2", "Remote hydrogen refueling", "hydrogen_capacity"),
        ):
            own = [
                event
                for event in events
                if (event["category"] == "activity" and event["label"] == label)
            ]

            capacity = int(remote.get(capacity_key, 1))

            busy = sum(event["observed_duration_min"] for event in own)

            facilities.append(
                dict(
                    facility=name,
                    capacity=capacity,
                    service_visits=len(own),
                    busy_slot_min=busy,
                    capacity_min=(capacity * horizon),
                    utilization_pct=(
                        100 * busy / (capacity * horizon) if capacity * horizon > 0 else None
                    ),
                    completed_services=sum(event["completed"] for event in own),
                )
            )

        chargers = []

        for gate in self.env.gates:
            if not gate.fixed_charger:
                continue

            own = [
                event
                for event in events
                if (
                    service_scenario(self.env, "electric") == "remote"
                    and event["category"] == "activity"
                    and event["label"] == "Electric recharging"
                    and json.loads(event["context"]).get("gate_id") == gate.gate_id
                )
            ]

            busy = sum(event["observed_duration_min"] for event in own)

            chargers.append(
                dict(
                    gate_id=gate.gate_id,
                    capacity=1,
                    charging_visits=len(own),
                    completed_services=sum(event["completed"] for event in own),
                    busy_min=busy,
                    utilization_pct=(100 * busy / horizon if horizon else 0.0),
                )
            )

        output(
            "fixed_charger_results.csv",
            chargers,
            [
                "gate_id",
                "capacity",
                "charging_visits",
                "completed_services",
                "busy_min",
                "utilization_pct",
            ],
        )

        restricted_gate_minutes = 0.0

        for gate in self.env.gates:
            relevant = [zone for zone in zones if gate.gate_id in zone["affected_gates"]]

            restrictions = [(zone["start_min"], zone["observed_end_min"]) for zone in relevant]

            restricted_gate_minutes += union_minutes(restrictions)

        return {
            **{
                f"{summary['queue']}_mean_queue": summary["mean_queue_length"]
                for summary in summaries
            },
            **{
                f"{facility['facility']}_utilization_pct": facility["utilization_pct"]
                for facility in facilities
            },
            "safety_restricted_gate_min": restricted_gate_minutes,
        }


OBSERVED = ["start_min", "end_min", "observed_end_min", "observed_duration_min", "completed"]


ZONE_FIELDS = [
    "zone_id",
    "aircraft_key",
    "kind",
    "phase",
    "centre_gate",
    "radius_m",
    "diameter_m",
    "active",
    "affected_gates",
    "reserved_gates",
    "local_nodes",
    "blocked_service_nodes",
    "blocked_service_edges",
    "service_centre_x_m",
    "service_centre_y_m",
] + OBSERVED


DECISION_FIELDS = [
    "decision_id",
    "time_min",
    "aircraft_key",
    "aircraft_type",
    "trigger",
    "dispatch_gate",
    "gate_id",
    "feasible",
    "reasons",
    "route_checked",
    "route_duration_min",
    "route_distance_m",
    "active_zone_ids",
    "selected_gate",
    "selected",
]
