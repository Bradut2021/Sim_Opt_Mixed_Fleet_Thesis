"""Taxi routes, taxi legs, surface reservations and hydrogen safety cycles."""

from __future__ import annotations

import math

import salabim as sim

from .service_roads import road_safety_centre, road_safety_footprint
from simopt_airport_operations.data_classes import TaxiLegPlan
from simopt_airport_operations.results import write_csv


class TaxiRouteUnavailableError(RuntimeError):
    """Raised when safety zones temporarily remove every valid taxi route."""


class SurfaceMovement:
    """Reserve route resources over each taxi leg's traversal intervals."""

    EPS = 1e-9

    def __init__(self, airport, clearance_min=0.0):
        """Initialize the surface-movement reservation system."""
        self.airport = airport
        self.env = airport.environment

        self.clearance_min = float(clearance_min)

        if not math.isfinite(self.clearance_min) or self.clearance_min < 0:
            raise ValueError("node_clearance_min must be finite and nonnegative")

        self.calendar = {}
        self.plans = []
        self.reservations = []

    def windows(self, route):
        """Create relative reservation windows for all resources used by a taxi route."""
        raw = {}
        sections = {}
        offset = 0.0

        for a, b, duration in zip(route.nodes, route.nodes[1:], route.edge_durations_min):
            edge = self.airport.network.edges[a, b]
            end = offset + duration

            keys = [("node", a), ("node", b), ("edge", " <-> ".join(sorted((a, b))))]

            for key in keys:
                raw.setdefault(key, []).append((offset, end + self.clearance_min))

            section = edge.get("conflict_section")

            if section:
                first, _ = sections.get(section, (offset, end))

                sections[section] = (first, end + self.clearance_min)

            offset = end

        for section, interval in sections.items():
            raw[("section", section)] = [interval]

        result = []

        # Merge consecutive reservations for the same resource.
        for key, intervals in raw.items():
            merged = []

            for start, end in sorted(intervals):
                if merged and start <= merged[-1][1] + self.EPS:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))

                else:
                    merged.append((start, end))

            result.extend((key, start, end) for start, end in merged)

        return result

    def book(self, aircraft, movement, route):
        """Reserve a conflict-free departure time for a complete taxi leg."""
        templates = self.windows(route)

        now = candidate = float(self.env.now())

        while True:
            shifted = candidate

            for key, start, end in templates:
                for old in self.calendar.get(key, ()):
                    if (
                        candidate + start < old["end_min"] - self.EPS
                        and old["start_min"] < candidate + end - self.EPS
                    ):
                        shifted = max(shifted, old["end_min"] - start)

            if shifted <= candidate + self.EPS:
                break

            candidate = shifted

        plan = TaxiLegPlan(
            len(self.plans) + 1,
            aircraft.result_key,
            movement,
            route,
            now,
            candidate,
            candidate + route.duration_min,
        )

        self.plans.append(plan)

        for (kind, resource), start, end in templates:
            row = dict(
                plan_id=plan.plan_id,
                aircraft_key=aircraft.result_key,
                movement=movement,
                resource_type=kind,
                resource_id=resource,
                start_min=candidate + start,
                end_min=candidate + end,
            )

            self.reservations.append(row)

            self.calendar.setdefault((kind, resource), []).append(row)

        return plan

    def nodes_not_cleared(self, nodes):
        """Return requested taxi nodes that still have active reservations."""
        now = float(self.env.now())

        return {
            node
            for node in nodes
            if any(
                reservation["end_min"] > now + self.EPS
                for reservation in self.calendar.get(("node", node), ())
            )
        }

    def export(self, directory, horizon):
        """Export taxi-leg plans and reservations."""
        plans = [
            dict(
                plan_id=plan.plan_id,
                aircraft_key=plan.aircraft_key,
                movement=plan.movement,
                requested_min=plan.requested_min,
                planned_departure_min=plan.departure_min,
                planned_arrival_min=plan.arrival_min,
                actual_start_min=plan.actual_start_min,
                actual_end_min=plan.actual_end_min,
                completed=(plan.actual_end_min is not None),
                path=" -> ".join(plan.route.nodes),
                distance_m=plan.route.distance_m,
                free_flow_min=plan.route.duration_min,
                motion_profile="shared_A_C",
                maximum_speed_kph=max(
                    (s.peak_speed_mps * 3.6 for s in plan.route.motion_segments), default=0.0
                ),
                conflict_wait_observed_min=max(
                    0.0, min(horizon, plan.departure_min) - plan.requested_min
                ),
            )
            for plan in self.plans
        ]

        write_csv(
            directory / "taxi_legs.csv",
            plans,
            [
                "plan_id",
                "aircraft_key",
                "movement",
                "requested_min",
                "planned_departure_min",
                "planned_arrival_min",
                "actual_start_min",
                "actual_end_min",
                "completed",
                "path",
                "distance_m",
                "free_flow_min",
                "motion_profile",
                "maximum_speed_kph",
                "conflict_wait_observed_min",
            ],
        )

        reserved = [
            dict(
                reservation,
                observed_duration_min=max(
                    0.0, min(horizon, reservation["end_min"]) - reservation["start_min"]
                ),
                cleared=(reservation["end_min"] <= horizon + self.EPS),
            )
            for reservation in self.reservations
        ]

        write_csv(
            directory / "movement_reservations.csv",
            reserved,
            [
                "plan_id",
                "aircraft_key",
                "movement",
                "resource_type",
                "resource_id",
                "start_min",
                "end_min",
                "observed_duration_min",
                "cleared",
            ],
        )

        overlap = 0.0

        for rows in self.calendar.values():
            previous_end = -float("inf")

            for reservation in sorted(rows, key=lambda reservation: reservation["start_min"]):
                overlap += max(
                    0.0,
                    min(horizon, previous_end, reservation["end_min"]) - reservation["start_min"],
                )

                previous_end = max(previous_end, reservation["end_min"])

        return dict(
            taxi_legs=len(plans),
            taxi_legs_completed=sum(plan["completed"] for plan in plans),
            movement_reservation_overlap_min=overlap,
        )


class TaxiLeg(sim.Component):
    """One aircraft movement, executed edge by edge on a reserved schedule."""

    def setup(self, aircraft, start_node, end_node, movement, on_depart=None, on_node=None):
        """Initialize one aircraft taxi movement."""
        self.aircraft = aircraft
        self.start_node = start_node
        self.end_node = end_node

        self.movement = movement
        self.on_depart = on_depart
        self.on_node = on_node

        self.done = sim.State(value=False, monitor=False, env=self.env)

    def process(self):
        """Execute the taxi movement from route selection to arrival."""
        airport = self.env.airport
        ac = self.aircraft

        category = {"taxi-in": "route_wait_in", "taxi-out": "route_wait_out"}.get(
            self.movement, "route_wait_remote"
        )

        baseline = airport.calculate_route(
            self.start_node, self.end_node, ignore_active_safety=True
        )

        # Hold at the gate before booking the taxi-out route.
        if self.movement == "taxi-out":
            wait = max(0.0, float(ac.info.etd) - baseline.duration_min - self.env.now())
            if wait > 0:
                with self.env.results.interval(
                    ac, "schedule_wait", "Waiting for scheduled departure"
                ):
                    self.hold(wait, mode="Waiting for scheduled departure")

        with self.env.results.interval(ac, category, f"Waiting for safe {self.movement} route"):
            while True:
                try:
                    route = airport.calculate_route(self.start_node, self.end_node)
                    break

                except TaxiRouteUnavailableError:
                    self.hold(self.env.constraint_poll_interval)

        plan = airport.surface.book(ac, self.movement, route)

        with self.env.results.interval(
            ac,
            "taxi_conflict_wait",
            f"Waiting for {self.movement} reservations",
            context={"plan_id": plan.plan_id, "movement": self.movement},
        ):
            self.hold(max(0.0, plan.departure_min - self.env.now()))

        plan.actual_start_min = float(self.env.now())

        prefix = {"taxi-in": "taxi_in", "taxi-out": "taxi_out"}.get(self.movement)

        if prefix:
            setattr(ac, prefix + "_start_time", self.env.now())
            setattr(ac, prefix + "_path", route.nodes)
            setattr(ac, prefix + "_distance_m", route.distance_m)

        if self.on_depart:
            self.on_depart()

        category = {"taxi-in": "taxi_in", "taxi-out": "taxi_out"}.get(
            self.movement, "remote_travel"
        )

        for a, b, motion in zip(route.nodes, route.nodes[1:], route.motion_segments):
            with self.env.results.interval(
                ac,
                category,
                self.movement,
                context={"plan_id": plan.plan_id, "from_node": a, "to_node": b},
            ):
                self.hold(motion.duration_min, mode=(f"{self.movement}: {a} -> {b}"))

            if self.on_node:
                self.on_node(b)

        plan.actual_end_min = float(self.env.now())

        if prefix:
            setattr(ac, prefix + "_end_time", self.env.now())
            setattr(ac, prefix + "_time", plan.actual_end_min - plan.actual_start_min)

        self.done.set(True)


class SafetyCycle:
    """Coordinate phase closures with existing aircraft movement reservations."""

    def __init__(self, airport, aircraft, kind, gate, maximum_diameter):
        """Initialize and reserve the maximum safety-zone footprint."""
        self.airport = airport
        self.aircraft = aircraft
        self.kind = kind
        self.gate = gate

        self.maximum_nodes, self.maximum_gates = airport.safety_footprint(gate, maximum_diameter)
        self.service_nodes = set()
        self.service_edges = set()
        self.clearing_trucks = set()

        self.nodes = set()
        self.gates = []
        self.phase = "waiting"
        self.active = False

        self.resources = {("node", node) for node in self.maximum_nodes} | {
            ("gate", affected_gate.gate_id) for affected_gate in self.maximum_gates
        }

        while any(self.resources & other.resources for other in airport.safety_cycles):
            aircraft.wait_for_constraint(
                aircraft.env.constraint_poll_interval,
                "Waiting for overlapping safety operation",
                self.maximum_gates,
            )

        airport.safety_cycles.append(self)

    def set_phase(self, phase, diameter):
        """Apply the safety footprint required for one operating phase."""
        self.phase = phase
        self.diameter_m = float(diameter)
        self.active = False

        self.nodes, self.gates = self.airport.safety_footprint(
            self.gate,
            diameter,
        )
        self.service_nodes, self.service_edges = road_safety_footprint(
            self.airport, self.gate, diameter) if self.kind == "hydrogen" else (set(), set())
        movements = getattr(self.airport, "service_road_movements", {})
        # Block new entries while trucks already on the link clear it.
        self.clearing_trucks = {
            truck_id for truck_id, movement in movements.items()
            if movement["moving"] and (
                self.service_nodes.intersection(movement["remaining_nodes"])
                or self.service_edges.intersection(zip(
                    movement["remaining_nodes"], movement["remaining_nodes"][1:])))
        }

        self.airport.refresh_safety_flags()

        results = self.aircraft.env.results
        service_centre = road_safety_centre(self.airport, self.gate)

        results.zone_transition(
            self.aircraft,
            self.kind,
            f"clearing_{phase}",
            self.gate,
            diameter / 2,
            self.gates,
            self.maximum_gates,
            blocked_nodes=self.nodes,
            blocked_service_nodes=self.service_nodes,
            blocked_service_edges=self.service_edges,
            service_centre=service_centre,
            active=False,
        )

        while self.airport.surface.nodes_not_cleared(self.nodes) or (
            self.clearing_trucks.intersection(movements)
        ) or any(
            gate.active_operations > 0 for gate in self.gates
        ):
            self.aircraft.wait_for_constraint(
                self.aircraft.env.constraint_poll_interval,
                "Waiting for safety-zone traffic and operations to clear",
                self.gates,
            )

        self.active = True

        self.airport.refresh_safety_flags()

        results.zone_transition(
            self.aircraft,
            self.kind,
            phase,
            self.gate,
            diameter / 2,
            self.gates,
            self.maximum_gates,
            blocked_nodes=self.nodes,
            blocked_service_nodes=self.service_nodes,
            blocked_service_edges=self.service_edges,
            service_centre=service_centre,
            active=True,
        )

    def release(self):
        """Release the completed safety cycle and reopen affected infrastructure."""
        if self in self.airport.safety_cycles:
            self.airport.safety_cycles.remove(self)

        self.airport.refresh_safety_flags()

        self.aircraft.env.results.end_zone(self.aircraft, self.kind)

        self.airport._activate_free_gates()
