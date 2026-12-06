"""The airport: layout, taxi and service-road networks, gate requests and safety zones."""

from __future__ import annotations

import math
from types import SimpleNamespace

import networkx as nx

from .service_policy import service_scenario
from .durations import fixed_fuel_duration
from .service_roads import ServiceRoadUnavailableError, active_road_closures, road_blocking_policy
from simopt_airport_operations.data_classes import ELYSIAN_E9X, AirportRoute, TaxiMotionSettings
from simopt_airport_operations.utils import (
    finite_quantity,
    calculate_taxi_motion,
    get_data_from_airport_gates,
    get_data_from_airport_layout,
    input_bool,
    input_text,
)
from .aircraft import Aircraft
from .gates import Gate
from .movement import SurfaceMovement, TaxiRouteUnavailableError


class Airport:
    """Manage the airport layout, infrastructure and gate assignments."""

    def __init__(
        self,
        environment,
        airport_gates_file,
        airport_layout_file,
        safety_zones: dict,
        movement_config: dict,
    ):
        """Initialize airport infrastructure, movement settings, and safety configuration."""
        self.environment = environment
        self.airport_gates_file = airport_gates_file
        self.airport_layout_file = airport_layout_file

        self.gates_sheet = movement_config.get("gates_sheet", "gates")
        self.layout_sheet = movement_config.get("layout_sheet", "network_edges")

        self.default_edge_speed_kph = float(movement_config.get("default_edge_speed_kph", 36.0))
        self.taxi_dynamics = TaxiMotionSettings(**movement_config.get("taxi_dynamics", {}))
        self.taxi_turns_sheet = movement_config.get("taxi_turns_sheet", "taxi_turns")
        self._taxi_profile_cache = {}

        self.avoid_active_safety_zones = bool(
            movement_config.get("avoid_active_safety_zones", True)
        )

        self.arrival_runway_configuration = str(movement_config["arrival_node"]).strip()
        self.departure_runway_configuration = str(movement_config["departure_node"]).strip()

        self.hydrogen_safety = dict(safety_zones["hydrogen"])
        self.hydrogen_safety.setdefault("service_road_blocking_gate_ids", ["A1"])
        self.hydrogen_safety.setdefault("service_road_blocking_min_diameter_m", 50.0)
        road_blocking_policy(self)
        limits = self.hydrogen_safety.get("on_stand_diameter_limits_m", {})
        if not isinstance(limits, dict) or any(
            not isinstance(gate, str) or not gate.strip() for gate in limits
        ):
            raise ValueError(
                "Hydrogen on_stand_diameter_limits_m must map stand IDs to maximum diameters"
            )
        self.hydrogen_safety["on_stand_diameter_limits_m"] = {
            gate: finite_quantity(
                limit, f"hydrogen.on_stand_diameter_limits_m.{gate}", positive=True
            )
            for gate, limit in limits.items()
        }

        self.h2_outer_safety_radius = float(self.hydrogen_safety["outer_diameter_m"]) / 2
        self.h2_refueling_safety_radius = float(self.hydrogen_safety["refueling_diameter_m"]) / 2

        self.electric_safety_diameter = 0.0
        self.electric_safety_radius = self.electric_safety_diameter / 2

        self.safety_cycles = []
        self.remote_visits = []

        self.movement_config = movement_config

        for value in [
            self.h2_outer_safety_radius,
            self.h2_refueling_safety_radius,
            self.electric_safety_radius,
        ]:
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(
                    "Safety diameters and phase durations must be finite and nonnegative"
                )

        self.hydrogen_safety["phase_durations_min"] = {
            phase: fixed_fuel_duration(spec, f"hydrogen.phase_durations_min.{phase}")
            for phase, spec in self.hydrogen_safety["phase_durations_min"].items()
        }

        if not self.avoid_active_safety_zones:
            raise ValueError("Safety-aware routing is required with movement reservations")

        self.network = self.create_airport_network()

        self.gates = self.create_gates()
        self.e9x_buffer_gate_id: str | None = None

        self.taxi_turns = self.load_taxi_turns()

        self.surface = SurfaceMovement(self, movement_config.get("node_clearance_min", 0.0))

        self.load_service_network()

        self.validate_gate_connections()

    @staticmethod
    def _normalise_columns(data, aliases: dict[str, tuple[str, ...]]):
        """Rename spreadsheet columns to the names used by the model."""
        available = {str(column).strip().casefold(): column for column in data.columns}

        rename_map = {}
        missing = []

        for canonical_name, accepted_names in aliases.items():
            source_name = next(
                (
                    available[name.strip().casefold()]
                    for name in accepted_names
                    if name.strip().casefold() in available
                ),
                None,
            )

            if source_name is None:
                missing.append(canonical_name)

            else:
                rename_map[source_name] = canonical_name

        if missing:
            raise ValueError(
                f"Airport input data is missing columns {missing}. "
                f"Available columns: {list(data.columns)}."
            )

        return data.rename(columns=rename_map)

    def create_airport_network(self) -> nx.DiGraph:
        """Build the directed airport movement network from the edge sheet."""
        if not self.airport_layout_file:
            raise ValueError("No airport layout file provided.")

        layout_data = get_data_from_airport_layout(
            self.airport_layout_file, sheet_name=self.layout_sheet
        )

        layout_data = self._normalise_columns(
            layout_data,
            {
                "edge_id": ("edge_id", "Edge ID"),
                "from_node": ("from_node", "From Node"),
                "to_node": ("to_node", "To Node"),
                "edge_type": ("edge_type", "Edge Type"),
                "direction": ("direction", "Direction"),
                "length_m": ("length_m", "Length m"),
            },
        )

        speed_column = next(
            (
                column
                for column in layout_data.columns
                if str(column).strip().casefold() in {"speed_kph", "speed kph", "speed km/h"}
            ),
            None,
        )

        network = nx.DiGraph()

        two_way_values = {"both", "two-way", "two_way", "bidirectional"}
        one_way_values = {"forward", "to", "one-way", "one_way"}

        for _, row in layout_data.iterrows():
            edge_id = str(row["edge_id"]).strip()
            from_node = str(row["from_node"]).strip()
            to_node = str(row["to_node"]).strip()
            direction = str(row["direction"]).strip().casefold()
            length_m = finite_quantity(row["length_m"], f"Edge {edge_id} length", positive=True)

            speed_kph = finite_quantity(
                row[speed_column] if speed_column is not None else self.default_edge_speed_kph,
                f"Edge {edge_id} speed",
                positive=True,
            )

            if not edge_id or not from_node or not to_node:
                raise ValueError("Airport edges require non-empty IDs and node names.")

            if direction not in two_way_values | one_way_values:
                raise ValueError(
                    f"Unsupported direction {row['direction']!r} on edge {edge_id}. "
                    "Use 'forward' or 'both'."
                )

            attributes = {
                "edge_id": edge_id,
                "edge_type": str(row["edge_type"]).strip(),
                "conflict_section": input_text(row.get("conflict_section", "")),
                "length_m": length_m,
                "speed_kph": speed_kph,
                "travel_time_min": length_m / (speed_kph * 1000 / 60),
            }

            network.add_edge(from_node, to_node, **attributes)

            if direction in two_way_values:
                network.add_edge(to_node, from_node, **attributes)

        return network

    def calculate_route(
        self, start_node: str, end_node: str, ignore_active_safety: bool = False
    ) -> AirportRoute:
        """Find a route around closed nodes and distinguish temporary blockages from disconnected routes."""
        permanent = self.network.copy()

        permanent.remove_nodes_from(self.get_other_gate_nodes(start_node, end_node))

        try:
            nx.shortest_path(
                permanent, source=start_node, target=end_node, weight="travel_time_min"
            )

        except (nx.NodeNotFound, nx.NetworkXNoPath) as error:
            raise ValueError(
                f"No airport route from {start_node!r} to {end_node!r} "
                "without crossing another gate. Check workbook connections."
            ) from error

        safety_nodes = (
            self.get_safety_blocked_taxi_nodes()
            if self.avoid_active_safety_zones and not ignore_active_safety
            else set()
        )

        if safety_nodes:
            permanent.remove_nodes_from(safety_nodes)

        try:
            return self.fastest_profiled_route(permanent, start_node, end_node)
        except (nx.NodeNotFound, nx.NetworkXNoPath) as error:
            raise TaxiRouteUnavailableError(
                f"No safe taxi route from {start_node!r} to {end_node!r}; "
                f"blocked nodes: {sorted(safety_nodes)}"
            ) from error

    def load_taxi_turns(self):
        """Read directed turns and fill missing radii from configuration."""
        # Load each turn in its direction of travel.
        data = get_data_from_airport_layout(self.airport_layout_file, self.taxi_turns_sheet)
        required = {"from_node", "via_node", "to_node", "turn_angle_deg", "radius_m"}
        if not required <= set(data.columns):
            raise ValueError(f"{self.taxi_turns_sheet} requires {sorted(required)}")
        turns = {}
        for _, row in data.iterrows():
            key = tuple(input_text(row[name]) for name in ("from_node", "via_node", "to_node"))
            if key in turns or not all(key) or key[0] == key[2]:
                raise ValueError(f"Invalid or duplicate taxi turn: {key}")
            if not self.network.has_edge(key[0], key[1]) or not self.network.has_edge(key[1], key[2]):
                raise ValueError(f"Taxi turn is not connected in network_edges: {key}")
            angle = finite_quantity(row["turn_angle_deg"], f"Turn angle {key}", positive=True)
            if angle >= 180:
                raise ValueError(f"Taxi turn {key} needs an explicit feasible curve, not a reversal")
            supplied = input_text(row["radius_m"])
            radius = (finite_quantity(supplied, f"Turn radius {key}", positive=True)
                      if supplied else self.taxi_dynamics.default_turn_radius_m)
            turns[key] = dict(radius_m=radius, angle_deg=angle,
                              radius_source="workbook" if supplied else "configured_default")
        return turns

    def profile_taxi_path(self, path):
        """Calculate and cache continuous speeds for one fixed path, at rest at each end."""
        path = tuple(path)
        if path not in self._taxi_profile_cache:
            edges = [self.network.edges[a, b] for a, b in zip(path, path[1:])]
            radii = [self.taxi_turns.get(tuple(path[i - 1:i + 2]), {}).get("radius_m")
                     for i in range(1, len(path) - 1)]
            segments = calculate_taxi_motion(
                path, [edge["length_m"] for edge in edges],
                [edge["speed_kph"] for edge in edges], radii, self.taxi_dynamics,
            )
            self._taxi_profile_cache[path] = AirportRoute(
                path, sum(edge["length_m"] for edge in edges),
                sum(segment.duration_min for segment in segments), segments,
            )
        return self._taxi_profile_cache[path]

    def fastest_profiled_route(self, network, start, end):
        """Find the fastest simple path including acceleration, turns and braking."""
        # Stop once the next travel-time lower bound exceeds the best profiled route.
        best = None
        for path in nx.shortest_simple_paths(network, start, end, weight="travel_time_min"):
            lower_bound = sum(network.edges[a, b]["travel_time_min"]
                              for a, b in zip(path, path[1:]))
            if best is not None and lower_bound >= best.duration_min - 1e-12:
                break
            route = self.profile_taxi_path(path)
            if best is None or route.duration_min < best.duration_min - 1e-12:
                best = route
        if best is None:
            raise nx.NetworkXNoPath(f"No taxi path from {start} to {end}")
        return best

    def get_safety_blocked_taxi_nodes(self):
        """Return all taxi nodes currently blocked by active safety cycles."""
        return (
            set().union(*(cycle.nodes for cycle in self.safety_cycles))
            if self.safety_cycles
            else set()
        )

    def get_taxi_in_route(self, gate: Gate) -> AirportRoute:
        """Calculate the taxi-in route from the arrival runway to a stand."""
        return self.calculate_route(self.arrival_runway_configuration, gate.network_node)

    def get_taxi_out_route(self, gate: Gate) -> AirportRoute:
        """Calculate the taxi-out route from a stand to the departure runway."""
        return self.calculate_route(gate.network_node, self.departure_runway_configuration)

    def validate_gate_connections(self) -> None:
        """Validate inbound and outbound routes for every gate."""
        all_gate_nodes = {gate.network_node for gate in self.gates}

        ids = {gate.gate_id for gate in self.gates}

        if len(ids) != len(self.gates):
            raise ValueError("Duplicate stand IDs in Excel")

        for gate in self.gates:
            if not gate.adjacent_gate_ids <= ids or gate.gate_id in gate.adjacent_gate_ids:
                raise ValueError(f"Invalid adjacent_gates for {gate.gate_id}")

            if not self.network.has_edge(
                gate.entry_node, gate.network_node
            ) or not self.network.has_edge(gate.network_node, gate.exit_node):
                raise ValueError(
                    f"Gate {gate.gate_id} entry/exit nodes do not match its network edges"
                )

            taxi_in_route = self.get_taxi_in_route(gate)
            taxi_out_route = self.get_taxi_out_route(gate)

            forbidden_gate_nodes = all_gate_nodes - {gate.network_node}

            invalid_in_nodes = set(taxi_in_route.nodes) & forbidden_gate_nodes
            invalid_out_nodes = set(taxi_out_route.nodes) & forbidden_gate_nodes

            if invalid_in_nodes or invalid_out_nodes:
                raise ValueError(
                    f"Routes for Gate {gate.gate_id} pass through "
                    f"other gates: "
                    f"{sorted(invalid_in_nodes | invalid_out_nodes)}."
                )

    def request_gate(self, aircraft: Aircraft) -> Gate | None:
        """Assign a reachable gate to the aircraft."""
        gate_routes = self.get_available_gate_routes(aircraft)
        aircraft.gate_selection_checks += 1

        selected_gate: Gate | None = None
        selected_route: AirportRoute | None = None

        planner = getattr(self.environment, "gate_planner", None)
        if planner is not None and planner.enabled:
            selected_gate, selected_route = planner.choose_live(aircraft, gate_routes)
        else:
            for gate, route in gate_routes:
                if gate is aircraft.assigned_gate:
                    selected_gate, selected_route = gate, route
                    break

        if selected_gate is None and gate_routes and not (planner is not None and planner.enabled):
            selected_gate, selected_route = min(
                gate_routes,
                key=lambda item: (item[1].duration_min, item[1].distance_m, item[0].gate_id),
            )

        self.environment.results.record_gate_decision(
            aircraft, aircraft._gate_candidates, selected_gate, trigger="arrival"
        )

        if selected_gate is not None:
            if aircraft not in selected_gate.gate_waiting_queue:
                aircraft.enter(selected_gate.gate_waiting_queue)
            selected_gate.assign_aircraft(aircraft)

            selected_gate.activate()

            return selected_gate

        aircraft.assigned_gate = None

        if aircraft.gate_wait_start_time is None:
            aircraft.gate_wait_start_time = self.environment.now()

        if aircraft not in self.environment.gate_waiting_queue:
            aircraft.enter(self.environment.gate_waiting_queue)

        self._activate_free_gates()

        return None

    def get_other_gate_nodes(self, start_node: str, end_node: str) -> set[str]:
        """Return stand nodes that cannot be used as intermediate nodes."""
        allowed_nodes = {start_node, end_node}

        return {gate.network_node for gate in self.gates if gate.network_node not in allowed_nodes}

    def select_waiting_aircraft_for_gate(self, gate: Gate) -> Aircraft | None:
        """Select a compatible queued aircraft, honouring gate reservations."""
        queue = self.environment.gate_waiting_queue

        current = gate.current_aircraft

        candidates = [current] if current is not None and current in queue else list(queue)

        for aircraft in candidates:
            if aircraft.assigned_gate is not None and aircraft is not current:
                continue

            planner = getattr(self.environment, "gate_planner", None)
            if planner is not None and planner.enabled and aircraft is not current:
                gate_routes = self.get_available_gate_routes(aircraft)
                preferred, _ = planner.choose_live(aircraft, gate_routes)
                if preferred is not gate:
                    continue

            candidate, _ = self.inspect_gate_candidate(aircraft, gate, honour_reservation=True)

            selected = gate if candidate["feasible"] else None

            self.environment.results.record_gate_decision(
                aircraft,
                [candidate],
                selected,
                trigger="queue_dispatch",
                dispatch_gate=gate.gate_id,
            )

            if selected:
                return aircraft

        return None

    def _activate_free_gates(self) -> None:
        """Recheck gate admission after a release, including nonlocal route closures."""
        queue = self.environment.gate_waiting_queue

        for gate in self.gates:
            pending_admission = gate.current_aircraft is not None and gate.current_aircraft in queue

            if (
                (not gate.occupied or pending_admission)
                and not gate.is_blocked
                and gate.assignable
                and not self.is_gate_restricted(gate)
                and gate.ispassive()
            ):
                gate.activate()

    def create_gates(self):
        """Create airport gates."""
        if self.airport_gates_file:
            return self.set_gates_from_file()

        raise ValueError("No airport gate file provided.")

    def set_gates_from_file(self):
        """Create gates from airport input data."""
        airport_data = get_data_from_airport_gates(
            self.airport_gates_file, sheet_name=self.gates_sheet
        )

        airport_data = self._normalise_columns(
            airport_data,
            {
                "Gate ID": ("Gate ID", "gate_id"),
                "Gate Type": ("Gate Type", "gate_type"),
                "Code": ("Code", "gate_code"),
                "X": ("X", "x"),
                "Y": ("Y", "y"),
                "entry_node": ("entry_node", "Entry Node"),
                "exit_node": ("exit_node", "Exit Node"),
            },
        )

        gates = []

        for _, row in airport_data.iterrows():
            gate = Gate(
                gate_id=str(row["Gate ID"]).strip(),
                gate_type=str(row["Gate Type"]).strip(),
                position=(float(row["X"]), float(row["Y"])),
                entry_node=str(row["entry_node"]).strip(),
                exit_node=str(row["exit_node"]).strip(),
                gate_code=str(row["Code"]).strip(),
                env=self.environment,
            )

            gate.assignable = input_bool(row.get("assignable", True))
            gate.fixed_charger = input_bool(row.get("fixed_charger", False))
            gate.adjacent_gate_ids = {
                value.strip()
                for value in input_text(row.get("adjacent_gates", "")).split(";")
                if value.strip()
            }
            gate.service_node = input_text(row.get("service_node", ""))

            gates.append(gate)

        return gates

    def static_gate_reasons(self, info, gate):
        """Share aircraft size and infrastructure rules with advance planning."""
        reasons = Aircraft._compatibility_reasons_from_inputs(
            SimpleNamespace(info=info, env=self.environment), gate)
        if self.hydrogen_terminal_restriction(info, gate):
            reasons.append("hydrogen_terminal_clearance")
        return reasons

    def hydrogen_terminal_restriction(self, info, gate):
        """Reject oversized on-stand H2 zones at terminal-adjacent stands."""
        if (getattr(info, "hydrogen_required_kg", 0.0) <= 0
                or service_scenario(self.environment, "hydrogen") != "on-stand"):
            return False
        settings = getattr(self, "hydrogen_safety", {})
        limit = settings.get("on_stand_diameter_limits_m", {}).get(gate.gate_id)
        if limit is None:
            return False
        peak = max(float(settings["outer_diameter_m"]), float(settings["refueling_diameter_m"]))
        return peak > float(limit)

    def e9x_buffer_conflict(self, first_gate, first_model, second_gate, second_model):
        """Check whether either position needs the stand occupied by the other."""
        buffer = self.e9x_buffer_gate_id
        return buffer is not None and (
            (first_model == ELYSIAN_E9X and second_gate == buffer)
            or (second_model == ELYSIAN_E9X and first_gate == buffer)
        )

    def has_e9x_buffer_conflict(self, aircraft, gate):
        """Check live assignments, including aircraft still taxiing to their stand."""
        return self.e9x_buffer_gate_id is not None and any(
            other.occupied and other is not gate and other.current_aircraft is not None
            and self.e9x_buffer_conflict(
                gate.gate_id,
                getattr(aircraft.info, "model", ""),
                other.gate_id,
                getattr(other.current_aircraft.info, "model", ""),
            )
            for other in self.gates
        )

    def inspect_gate_candidate(
        self, aircraft: Aircraft, gate: Gate, honour_reservation: bool = False
    ):
        """Evaluate whether an aircraft can currently use a gate."""
        reasons = list(aircraft.gate_compatibility_reasons(gate))

        if gate.occupied and not (honour_reservation and gate.current_aircraft is aircraft):
            reasons.append("occupied")

        if gate.is_blocked:
            reasons.append("gate_blocked")

        if self.is_gate_restricted(gate):
            reasons.append("safety_restriction")

        if self.has_e9x_buffer_conflict(aircraft, gate):
            reasons.append("e9x_clearance_buffer")

        checked = not reasons
        route = None

        if checked:
            try:
                route = self.get_taxi_in_route(gate)

            except TaxiRouteUnavailableError:
                reasons.append("taxi_route_blocked")

        candidate = dict(
            gate_id=gate.gate_id,
            feasible=not reasons,
            reasons=reasons,
            route_checked=checked,
            route_duration_min=(route.duration_min if route else None),
            route_distance_m=(route.distance_m if route else None),
            active_zone_ids=(self.environment.results.active_zone_ids()),
        )

        return candidate, route

    def get_available_gate_routes(self, aircraft: Aircraft) -> list[tuple[Gate, AirportRoute]]:
        """Return all currently feasible gates and their taxi-in routes."""
        gate_routes = []
        candidates = []

        for gate in self.gates:
            candidate, route = self.inspect_gate_candidate(aircraft, gate)

            candidates.append(candidate)

            if candidate["feasible"]:
                gate_routes.append((gate, route))

        aircraft._gate_candidates = candidates

        return gate_routes

    def safety_footprint(self, gate, diameter):
        """Map a diameter to affected gates and taxi nodes."""
        diameter = float(diameter)

        if not math.isfinite(diameter) or diameter < 0:
            raise ValueError("Safety diameter must be finite and nonnegative")

        affected = [gate]
        nodes = set()

        if diameter > 20:
            nodes.add(gate.entry_node)

        if diameter > 40:
            neighbouring_gates = [
                other_gate
                for other_gate in self.gates
                if (
                    other_gate is not gate
                    and (
                        other_gate.gate_id in gate.adjacent_gate_ids
                        or math.dist(other_gate.position, gate.position) <= diameter / 2
                    )
                )
            ]

            affected += neighbouring_gates

            nodes.update(other_gate.network_node for other_gate in neighbouring_gates)

        return (nodes.intersection(self.network), affected)

    def is_gate_restricted(self, gate, owner=None):
        """Check whether a gate is restricted by an active safety cycle."""
        return any(
            gate in cycle.gates and cycle.aircraft is not owner for cycle in self.safety_cycles
        )

    def refresh_safety_flags(self):
        """Update gate safety flags from all currently active safety cycles."""
        for gate in self.gates:
            gate.h2_clearance_owner = None
            gate.h2_reservation_owner = None
            gate.h2_safety_phase = None
            gate.electric_safety_owners.clear()

        for cycle in self.safety_cycles:
            if cycle.kind == "hydrogen":
                for gate in cycle.maximum_gates:
                    gate.h2_reservation_owner = cycle.aircraft

                for gate in cycle.gates:
                    gate.h2_clearance_owner = cycle.aircraft
                    gate.h2_safety_phase = cycle.phase

            else:
                for gate in cycle.gates:
                    gate.electric_safety_owners.add(str(cycle.aircraft.info.id))

    def load_service_network(self):
        """Load the road network used by service vehicles."""
        nodes = get_data_from_airport_layout(
            self.airport_layout_file,
            self.movement_config["service_nodes_sheet"],
        )
        edges = get_data_from_airport_layout(
            self.airport_layout_file,
            self.movement_config["service_edges_sheet"],
        )

        self.service_network = nx.DiGraph()

        self.service_locations = {}
        self.service_road_movements = {}
        self._road_access_impact_cache = {}
        segment_length = finite_quantity(
            self.movement_config.get("service_segment_length_m", 25.0),
            "airport_movement.service_segment_length_m", positive=True)

        for _, row in nodes.iterrows():
            name = input_text(row["node_id"])

            if not name or name in self.service_locations:
                raise ValueError(f"Missing or duplicate service node {name!r}")

            item = dict(
                node_type=input_text(row["node_type"]),
                energy_type=input_text(row["energy_type"]),
                gate_id=input_text(row["gate_id"]),
                x_m=float(row["X_m"]),
                y_m=float(row["Y_m"]),
            )
            if not all(math.isfinite(item[coordinate]) for coordinate in ("x_m", "y_m")):
                raise ValueError(f"Service node {name} needs finite metre coordinates")

            self.service_locations[name] = item

            self.service_network.add_node(
                name,
                **item,
            )

        for _, row in edges.iterrows():
            a = input_text(row["from_node"])
            b = input_text(row["to_node"])
            length = float(row["length_m"])
            speed = float(row["speed_kph"])
            direction = input_text(row["direction"]).lower()

            if a not in self.service_network or b not in self.service_network:
                raise ValueError(f"Unknown node on service-road edge {row['edge_id']}")

            if not all(math.isfinite(value) and value > 0 for value in (length, speed)):
                raise ValueError("Service-road lengths and speeds must be finite and positive")

            if direction not in {
                "both",
                "forward",
                "to",
            }:
                raise ValueError("Service-road direction must be both or forward")

            attr = dict(
                edge_id=input_text(row["edge_id"]),
                length_m=length,
                travel_time_min=(length / (speed * 1000 / 60)),
            )

            start = self.service_locations[a]
            end = self.service_locations[b]
            count = max(1, math.ceil(math.hypot(
                end["x_m"] - start["x_m"], end["y_m"] - start["y_m"]) / segment_length))
            chain = [a]
            for index in range(1, count):
                name = f"{attr['edge_id']}_ROAD_{index}"
                if name in self.service_locations:
                    raise ValueError(f"Duplicate service-road intermediate node {name}")
                point = dict(node_type="roadpoint", energy_type="", gate_id="",
                    x_m=start["x_m"] + (end["x_m"] - start["x_m"]) * index / count,
                    y_m=start["y_m"] + (end["y_m"] - start["y_m"]) * index / count)
                self.service_locations[name] = point
                self.service_network.add_node(name, **point)
                chain.append(name)
            chain.append(b)
            segment = dict(attr, length_m=length / count,
                           travel_time_min=attr["travel_time_min"] / count)
            for origin, destination in zip(chain, chain[1:]):
                self.service_network.add_edge(origin, destination, **segment)
                if direction == "both":
                    self.service_network.add_edge(destination, origin, **segment)

    def truck_route(self, start_node, end_node, *, ignore_active_safety=False, truck_id=None):
        """Find a permitted service route, distinguishing closures from missing roads."""
        graph = self.service_network
        # Apply live closures when routing a moving truck.
        blocked_nodes, blocked_edges = (
            (set(), set()) if ignore_active_safety else (active_road_closures(self, truck_id))
        )
        if blocked_nodes or blocked_edges:
            graph = graph.copy()
            graph.remove_nodes_from(blocked_nodes)
            graph.remove_edges_from(blocked_edges)
        try:
            nodes = nx.shortest_path(graph, start_node, end_node, weight="travel_time_min")

        except (nx.NodeNotFound, nx.NetworkXNoPath) as error:
            if (
                start_node in self.service_network
                and end_node in self.service_network
                and nx.has_path(self.service_network, start_node, end_node)
            ):
                raise ServiceRoadUnavailableError(
                    f"Hydrogen safety closes service route {start_node} -> {end_node}"
                ) from error
            raise ValueError(
                f"No service-road route from {start_node} to {end_node}; check Excel"
            ) from error

        edges = [self.service_network.edges[a, b] for a, b in zip(nodes, nodes[1:])]

        return AirportRoute(
            tuple(nodes),
            sum(edge["length_m"] for edge in edges),
            sum(edge["travel_time_min"] for edge in edges),
        )

    def _configure_fixed_chargers(self, config):
        """Load the fixed charger locations for the selected layout."""
        charger_rates = config.get("fixed_charging_power_kw")
        if not isinstance(charger_rates, dict):
            raise ValueError("remote_service.fixed_charging_power_kw must map stand IDs to kW")

        assignable = {gate.gate_id: gate for gate in self.gates if gate.assignable}
        e9x_power = config.get("e9x_charging_power_kw")
        buffer = config.get("e9x_buffer_gate_id")
        if e9x_power is None:
            legacy_ids = {gate_id for gate_id, gate in assignable.items() if gate.fixed_charger}
            if set(charger_rates) != legacy_ids:
                raise ValueError(f"Supply fixed_charging_power_kw for exactly {sorted(legacy_ids)}")
        else:
            if not set(charger_rates) <= assignable.keys():
                raise ValueError("E9X chargers must be at assignable stands")
            if not isinstance(buffer, str) or buffer not in assignable:
                raise ValueError("The E9X buffer must be an assignable stand")
            if not set(charger_rates) - {buffer}:
                raise ValueError("At least one fixed charger must be outside the E9X buffer stand")
            e9x_power = finite_quantity(
                e9x_power, "remote_service.e9x_charging_power_kw", positive=True
            )

        if not charger_rates:
            raise ValueError("At least one assignable gate must have a fixed charger")
        rates = {
            gate_id: finite_quantity(rate, f"Charger {gate_id} kW", positive=True)
            for gate_id, rate in charger_rates.items()
        }
        if e9x_power is not None and e9x_power < max(rates.values()):
            raise ValueError("The E9X charger rating must cover the smaller-aircraft power cap")

        active = e9x_power is None or service_scenario(self.environment, "electric") == "remote"
        self.e9x_buffer_gate_id = buffer if active and e9x_power is not None else None
        for gate in self.gates:
            gate.fixed_charger = active and gate.gate_id in rates
            gate.fixed_charging_power_kw = rates.get(gate.gate_id) if gate.fixed_charger else None
            gate.e9x_charging_power_kw = (
                e9x_power if gate.fixed_charger and gate.gate_id != buffer else None)

    def configure_remote(self, config):
        """Configure fixed remote hydrogen and electric energy infrastructure."""
        self.remote_h2_rate_per_min = finite_quantity(
            config.get("hydrogen_refueling_rate_kg_per_min"),
            "remote_service.hydrogen_refueling_rate_kg_per_min",
            positive=True,
        )
        self._configure_fixed_chargers(config)

        self.remote_h2_stand = next(
            (gate for gate in self.gates if gate.gate_id == config["hydrogen_stand_id"]), None
        )

        if self.remote_h2_stand is None or self.remote_h2_stand.assignable:
            raise ValueError(
                "The configured remote H2 stand must exist and be non-assignable in Excel"
            )

        self.remote_exit_node = config["hydrogen_exit_clear_node"]

        if self.remote_exit_node not in self.network:
            raise ValueError("The remote H2 exit-clear node is absent from the network")

        for gate in self.gates:
            if not gate.assignable:
                continue

            self.calculate_route(
                gate.network_node, self.remote_h2_stand.network_node, ignore_active_safety=True
            )

            route = self.calculate_route(
                self.remote_h2_stand.network_node, gate.network_node, ignore_active_safety=True
            )

            # Check that return paths cross the remote bay's exit-clearance node.
            if self.remote_exit_node not in route.nodes[1:]:
                raise ValueError(
                    f"RH1 return route to {gate.gate_id} must clear {self.remote_exit_node}"
                )
