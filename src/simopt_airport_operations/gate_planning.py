"""Plan gate assignments in rolling windows and update them at arrival."""
import math
from .service_policy import service_scenario
from .durations import expected_duration, handling_profile_code
from .service_roads import road_access_metrics, road_safety_footprint
from copy import deepcopy
from dataclasses import dataclass

from .data_classes import ELYSIAN_E9X, AircraftInfo, ElectricChargingProfile, EnergyServiceType
from .results import keyed_rng, observed_transfer, write_csv
from .utils import (
    finite_quantity,
    get_data_from_flight_schedule,
    get_elapsed_time_from_start,
    hydrogen_ground_blocks,
    input_text,
    parse_aircraft_charging_inputs,
    parse_aircraft_code,
    parse_energy_requirements,
)


POLICIES = ("random", "safety_aware", "shortest_taxi")

PHASES = ("connection", "initial_purging", "chill-down", "refueling",
          "final_purging", "disconnection")

SCORE_WEIGHTS = dict(gate_wait=0.20, taxi=0.05, hydrogen=0.30,
                     service_road=0.10, charger=0.15, resource=0.20)

TIME_SCORE_NAMES = tuple(name for name in SCORE_WEIGHTS if name != "charger")


def parse_gate_planning(settings=None):
    """Parse gate policy, planning windows and scoring weights."""

    defaults = dict(policy="shortest_taxi", planning_window_hours=4,
        gate_buffer_min=5.0, safety_buffer_min=2.0,
        recheck_interval_min=0.5, overrun_buffer_min=5.0,
        score_weights=SCORE_WEIGHTS,
        score_normalisation="block_time", score_clip=True)
    supplied = {} if settings is None else settings

    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError(f"gate_assignment accepts only {sorted(defaults)}")
    parsed = {**deepcopy(defaults),
              **{key: deepcopy(value) for key, value in supplied.items()}}
    if parsed["policy"] not in POLICIES:
        raise ValueError(f"gate_assignment.policy must be one of {POLICIES}")

    for name in defaults:
        if name in ("policy", "score_weights", "score_normalisation", "score_clip"):
            continue
        parsed[name] = finite_quantity(parsed[name], f"gate_assignment.{name}",
            positive=name in ("planning_window_hours", "recheck_interval_min", "overrun_buffer_min"))

    hours = parsed["planning_window_hours"]
    if hours > 24 or not math.isclose(24 / hours, round(24 / hours), abs_tol=1e-9):
        raise ValueError("planning_window_hours must divide a 24-hour day")

    values = parsed["score_weights"]
    if not isinstance(values, dict) or set(values) - set(SCORE_WEIGHTS):
        raise ValueError(f"gate_assignment.score_weights accepts only {sorted(SCORE_WEIGHTS)}")
    parsed["score_weights"] = {key: finite_quantity(values.get(key, default),
                                 f"gate_assignment.score_weights.{key}")
                               for key, default in SCORE_WEIGHTS.items()}
    total = sum(parsed["score_weights"].values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("At least one gate-assignment score weight must be positive")
    parsed["score_weights"] = {key: value / total for key, value in parsed["score_weights"].items()}

    if parsed["score_normalisation"] != "block_time":
        raise ValueError("score_normalisation must be 'block_time'")
    if parsed["score_clip"] is not True:
        raise ValueError("score_clip must be true: gate score terms must stay in [0,1]")

    return parsed


def planned_block_time(flight):
    """Return the scheduled ground interval in minutes."""
    eta, etd = flight.info.eta, flight.info.etd
    if (isinstance(eta, bool) or isinstance(etd, bool)
            or not math.isfinite(eta) or not math.isfinite(etd) or etd <= eta):
        raise ValueError(f"Aircraft {flight.info.id}: block-time normalisation requires "
                         "finite scheduled times with ETD greater than ETA")
    return float(etd - eta)


def normalise_cost(value, name, settings, block_time_min=None):
    """Scale time costs by scheduled ground time and preserve the binary charger cost."""
    if name not in SCORE_WEIGHTS:
        raise ValueError(f"Unknown gate score criterion {name!r}")
    if isinstance(value, bool):
        raise ValueError("Gate score costs must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Gate score costs must be finite")
    if name == "charger":
        if value not in (0.0, 1.0):
            raise ValueError("Charger preservation must be binary")
        return value, False
    if name in TIME_SCORE_NAMES:
        if (block_time_min is None or isinstance(block_time_min, bool)
                or not math.isfinite(block_time_min) or block_time_min <= 0):
            raise ValueError("Time score costs require a finite, positive block_time_min")
        scaled = value / block_time_min
        return min(1.0, max(0.0, scaled)), value < 0 or value > block_time_min


def overlap(first, second, buffer=0.0):
    """Measure the overlap of two half-open time intervals in minutes."""

    if first[1] <= first[0] or second[1] <= second[0]:
        return 0.0
    return max(0.0, min(first[1] + buffer, second[1]) - max(first[0] - buffer, second[0]))


def merged_intervals(intervals):
    """Merge overlapping exposure intervals before summing their duration."""
    # Merge simultaneous exposures before summing their duration.
    merged = []
    for start, end in sorted((a, b) for a, b in intervals if b > a):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


@dataclass(frozen=True)
class ScheduledFlight:
    index: int
    info: AircraftInfo
    initial_soc: float | None


def prepare_schedule(env, file_name):
    """Validate a schedule once and share its immutable inputs with arrivals."""

    table = get_data_from_flight_schedule(file_name)
    flights = []
    previous = -1.0

    fuel_types = {"Conventional": "SAF", "Hydrogen": "LH2",
                  "Electric": "electricity", "Hybrid-electric": "SAF/electricity"}

    for index, (_, row) in enumerate(table.iterrows()):
        registration = row["Aircraft Registration"]
        label = f"Schedule row {index + 2} ({registration})"
        inputs = row
        kind = input_text(inputs["Aircraft Type"])
        code = parse_aircraft_code(inputs.get("Aircraft Code", inputs.get("Code")), label)
        eta = get_elapsed_time_from_start(row["Arrival Time"], env.start_time)
        etd = get_elapsed_time_from_start(row["Departure Time"], env.start_time)

        if eta < 0 or eta < previous or etd < eta:
            raise ValueError(f"{label}: sort arrivals and ensure departure is after arrival")
        previous = eta

        profile_code = handling_profile_code(
            env.turnaround_config, code, input_text(inputs.get("Aircraft Model"))
        )
        profiles = env.turnaround_config["hydrogen_passenger_by_code" if kind == "Hydrogen"
                                        else "parallel_handling_by_code"]
        if profile_code not in profiles:
            raise ValueError(f"{label}: no handling profile for handling code {profile_code}")

        demand = parse_energy_requirements(inputs, kind, label)
        env.fuel_truck_fleet.validate_demand(demand, env.energy_service_scenario, label)
        demand.update(parse_aircraft_charging_inputs(
            inputs, kind, demand, env.electric_charging_config, label
        ))

        info = AircraftInfo(id=registration, eta=eta, etd=etd,
            type=kind, code=code, fuel_type=fuel_types[kind],
            battery_max_capacity=demand["battery_max_capacity"],
            saf_required_kg=demand["saf_required_kg"], hydrogen_required_kg=demand["hydrogen_required_kg"],
            electric_required_kwh=demand["electric_required_kwh"],
            max_charge_c_rate=demand["max_charge_c_rate"],
            model=input_text(inputs.get("Aircraft Model")))

        if not any(not env.airport.static_gate_reasons(info, gate) for gate in env.gates):
            raise ValueError(f"{label}: no compatible stand/infrastructure")

        flights.append(ScheduledFlight(index, info, demand["state_of_charge"]))
    return flights


class ResourceForecast:
    """Forecast service availability on a separate planning calendar."""

    def __init__(self, planner):
        self.planner = planner
        self.now = float(planner.env.now())
        fleet = planner.env.fuel_truck_fleet
        self.trucks, self.trailers = {}, {}
        self.depot_bays, self.refill_bays = {}, {}
        self.slots = {"remote-h2": self.now}
        self.seeded = set()
        self.jobs = []
        self.active_releases = {}

        for kind, spec in fleet.settings.items():
            self.depot_bays[kind] = [self.now] * spec.depot_capacity
            if spec.trailers is not None:
                self.refill_bays[kind] = [self.now] * spec.trailers.refill_capacity
        for trailer in sorted(fleet.trailers, key=lambda t: t.trailer_id):
            self.trailers[trailer.trailer_id] = dict(
                id=trailer.trailer_id, kind=trailer.energy_type, capacity=trailer.capacity,
                stock=float(trailer.remaining_quantity), ready=self.now,
                owner=trailer.truck.truck_id if trailer.truck else None)

        waiting = []
        for trailer in fleet.trailers:
            job = trailer.refill_job
            if job is None:
                continue
            copy = self.trailers[trailer.trailer_id]
            spec = trailer.settings
            duration = (spec.trailers.offsite_refill_time_min
                        if spec.trailers.offsite_refill_time_min is not None
                        else job["quantity_kg"] / spec.depot_rate_per_min)
            if job["start_min"] is None:
                waiting.append((job["requested_min"], trailer.trailer_id, duration))
            else:
                end = max(self.now, job["start_min"] + duration)
                bays = self.refill_bays[trailer.energy_type]
                index = min(range(len(bays)), key=lambda i: bays[i])
                bays[index] = end
                copy.update(ready=end, stock=copy["capacity"])
        for _, trailer_id, duration in sorted(waiting):
            copy = self.trailers[trailer_id]
            end = self.use_bay(self.refill_bays[copy["kind"]], self.now, duration)
            copy.update(ready=end, stock=copy["capacity"])

        for truck in sorted(fleet.trucks, key=lambda t: t.truck_id):
            self.trucks[truck.truck_id] = dict(id=truck.truck_id, kind=truck.energy_type,
                spec=truck.settings, free=self.now, location=truck.location,
                stock=float(truck.remaining_quantity),
                trailer=truck.trailer.trailer_id if truck.trailer else None,
                commitments=[])
        for truck in sorted(fleet.trucks, key=lambda t: (
                t.state_name not in ("replenishing", "trailer_swap"), t.truck_id)):
            self.seed_truck(truck)

        remote = getattr(planner.airport, "remote_h2_stand", None)
        aircraft = getattr(remote, "current_aircraft", None)
        if aircraft is not None:
            index = aircraft.schedule_index
            flight = planner.flights[index]
            visit = next((row for row in reversed(planner.airport.remote_visits)
                          if row["aircraft_key"] == aircraft.result_key), {})
            home = aircraft.assigned_gate
            outward = planner.route(home.network_node, remote.network_node)
            back = planner.route(remote.network_node, home.network_node)
            arrived = visit.get("arrived_min")
            if arrived is None:
                departed = visit.get("home_departed_min")
                arrived = max(self.now, (self.now if departed is None else departed) + outward.duration_min)
            serviced = visit.get("departed_min")
            if serviced is None:
                serviced = max(self.now + planner.settings["overrun_buffer_min"],
                    arrived + planner.hydrogen_overhead()
                    + flight.info.hydrogen_required_kg / planner.airport.remote_h2_rate_per_min)
            exit_index = back.nodes.index(planner.airport.remote_exit_node)
            released = visit.get("released_min")
            if released is None:
                released = serviced + sum(back.edge_durations_min[:exit_index])
            self.slots["remote-h2"] = max(self.now, released)
            self.active_releases[index, EnergyServiceType.HYDROGEN.value] = serviced + back.duration_min
            self.seeded.add((index, EnergyServiceType.HYDROGEN.value))

    def clone(self):
        clone = object.__new__(ResourceForecast)
        clone.planner, clone.now = self.planner, self.now
        clone.trucks = {key: dict(value, commitments=list(value["commitments"]))
                        for key, value in self.trucks.items()}
        clone.trailers = {key: dict(value) for key, value in self.trailers.items()}
        clone.depot_bays = {key: list(value) for key, value in self.depot_bays.items()}
        clone.refill_bays = {key: list(value) for key, value in self.refill_bays.items()}
        clone.slots, clone.seeded, clone.jobs = dict(self.slots), set(self.seeded), list(self.jobs)
        clone.active_releases = dict(self.active_releases)
        return clone

    @staticmethod
    def use_bay(bays, ready, duration):
        index = min(range(len(bays)), key=lambda i: (bays[i], i))
        end = max(ready, bays[index]) + duration
        bays[index] = end
        return end

    def travel(self, origin, destination):
        if origin == destination:
            return 0.0
        return self.planner.env.fuel_truck_fleet.route(origin, destination).duration_min

    def seed_truck(self, truck):
        """Initialise truck forecasts from current work and remaining stock."""
        copy = self.trucks[truck.truck_id]
        request = truck.mission
        if request is not None:
            aircraft = request.aircraft
            flight = self.planner.flights.get(aircraft.schedule_index)
            if flight is None:
                raise ValueError("A live truck mission has no scheduled flight for resource planning")
            gate = aircraft.assigned_gate
            kind = truck.energy_type
            # Forecast the remaining quantity on this trailer visit.
            duration = (request.quantity / truck.settings.delivery_rate_per_min
                        if kind is EnergyServiceType.HYDROGEN else
                        self.planner.transfer_duration(flight, kind, truck.settings.delivery_rate_per_min))
            phases = self.planner.airport.hydrogen_safety["phase_durations_min"]
            before = sum(expected_duration(phases.get(p, 0.0)) for p in PHASES[:3]) if kind is EnergyServiceType.HYDROGEN else 0.0
            after = sum(expected_duration(phases.get(p, 0.0)) for p in PHASES[4:]) if kind is EnergyServiceType.HYDROGEN else 0.0
            if request.service_start_min is not None:
                release = request.service_start_min + duration + after
            else:
                arrived = aircraft.gate_arrival_time
                if arrived is None:
                    assigned = aircraft.gate_assignment_time
                    arrived = (self.now if assigned is None else assigned) + self.planner.route(
                        self.planner.airport.arrival_runway_configuration, gate.network_node).duration_min
                ready = arrived + self.planner.energy_offset(flight, kind, gate)
                truck_arrived = request.arrived_min
                if truck_arrived is None:
                    truck_arrived = request.dispatched_min + request.outbound_route.duration_min
                release = max(self.now, ready, truck_arrived) + before + duration + after
            if release <= self.now:
                release = self.now + self.planner.settings["overrun_buffer_min"]
            delivered = 0.0
            event = request.inventory_event
            if event is not None:
                delivered = observed_transfer(event["quantity"], event["rate_per_min"],
                    event["start_min"], event["end_min"], self.now, profile=event.get("_charging_profile"))
            planned_quantity = (request.quantity if kind is EnergyServiceType.HYDROGEN else
                                self.planner.transfer_quantity(flight, kind, truck.settings.delivery_rate_per_min))
            copy["stock"] = max(0.0, copy["stock"] - max(0.0, planned_quantity - delivered))
            if copy["trailer"] is not None:
                self.trailers[copy["trailer"]]["stock"] = copy["stock"]
            copy["commitments"].append((flight.info.eta, release))
            self.active_releases[flight.index, kind.value] = release
            self.return_after_service(copy, gate.service_node, release)
            self.seeded.add((flight.index, kind.value))
            return

        if truck.available:
            return
        event = truck.state_events[-1]
        destination = event.get("destination")
        ready = self.now
        if destination and event.get("origin"):
            ready = max(self.now, event["start_min"] + self.travel(event["origin"], destination))
            copy["location"] = destination
        if truck.replenishment is not None or copy["trailer"] is None and copy["spec"].trailers:
            replenishment = truck.replenishment or {}
            if truck.state_name == "replenishing" and replenishment.get("start_min") is not None:
                ready = max(self.now, replenishment["start_min"]
                            + replenishment["quantity"] / copy["spec"].depot_rate_per_min)
                copy["stock"] = copy["spec"].capacity
                copy["location"] = copy["spec"].depot_id
                self.use_bay(self.depot_bays[truck.energy_type], self.now, ready-self.now)
            elif truck.state_name == "trailer_swap":
                ready = max(self.now, event["start_min"] + copy["spec"].trailers.swap_time_min)
                held = next((t for t in self.trailers.values() if t["owner"] == copy["id"]), None)
                if held is not None:
                    copy.update(trailer=held["id"], stock=held["stock"])
                    self.use_bay(self.depot_bays[truck.energy_type], self.now, ready-self.now)
                else:
                    ready = self.replenish(copy, ready)
            else:
                ready = self.replenish(copy, ready)
        copy["free"] = ready

    def replenish(self, truck, ready):
        """Predict a stock refill or trailer swap, including supply-slot queues."""
        spec, kind = truck["spec"], truck["kind"]
        ready += self.travel(truck["location"], spec.depot_id)
        truck["location"] = spec.depot_id
        if spec.trailers is None:
            duration = max(0.0, spec.capacity - truck["stock"]) / spec.depot_rate_per_min
            ready = self.use_bay(self.depot_bays[kind], ready, duration)
            truck["stock"] = spec.capacity
            return ready

        # Record trailer refill on a separate supply calendar.
        if truck["trailer"] is not None:
            trailer = self.trailers[truck["trailer"]]
            missing = max(0.0, trailer["capacity"] - truck["stock"])
            duration = (spec.trailers.offsite_refill_time_min
                        if spec.trailers.offsite_refill_time_min is not None
                        else missing / spec.depot_rate_per_min)
            end = ready if missing <= 1e-8 else self.use_bay(self.refill_bays[kind], ready, duration)
            trailer.update(owner=None, ready=end, stock=trailer["capacity"])
            truck["trailer"] = None
        available = [t for t in self.trailers.values() if t["kind"] is kind and t["owner"] is None]
        if not available:
            available = [t for t in self.trailers.values()
                         if t["kind"] is kind and t["owner"] == truck["id"]]
        if not available:
            raise ValueError(f"No forecast replacement trailer for {kind.value}")
        earliest = max(ready, min(t["ready"] for t in available))
        trailer = min((t for t in available if t["ready"] <= earliest + 1e-8), key=lambda t: t["id"])
        ready = self.use_bay(self.depot_bays[kind], earliest, spec.trailers.swap_time_min)
        trailer["owner"] = truck["id"]
        truck.update(trailer=trailer["id"], stock=trailer["stock"])
        return ready

    def return_after_service(self, truck, origin, release):
        truck["location"] = origin
        spec = truck["spec"]
        if truck["stock"] <= spec.capacity * spec.replenish_below_fraction + 1e-8:
            truck["free"] = self.replenish(truck, release)
        else:
            parking = self.planner.env.fuel_truck_fleet.platform_parking_id
            truck["free"] = release + self.travel(origin, parking)
            truck["location"] = parking

    def reserve_mobile(self, flight, kind, quantity, gate, ready, assignment, forced=None,
                       continuation=False):
        """Reserve one provider visit, or successive trailer visits for hydrogen."""
        if kind is not EnergyServiceType.HYDROGEN:
            return self._reserve_mobile_visit(flight, kind, quantity, gate, ready, assignment, forced)

        capacity = max(t["spec"].capacity for t in self.trucks.values() if t["kind"] is kind)
        remaining, deliveries = quantity, []
        while remaining > 1e-8:
            portion = min(remaining, capacity)
            visit = self._reserve_mobile_visit(
                flight, kind, portion, gate, ready, assignment, forced,
                continuation=continuation or bool(deliveries))
            deliveries.append(visit)
            remaining = max(0.0, remaining - portion)
            ready = assignment = visit["released_min"]
            forced = None
        if len(deliveries) == 1:
            return deliveries[0]
        return dict(deliveries[0], released_min=deliveries[-1]["released_min"],
                    transfer_duration_min=sum(job["transfer_duration_min"] for job in deliveries),
                    wait_min=sum(job["wait_min"] for job in deliveries),
                    requested_quantity=quantity,
                    predicted_delivered_quantity=quantity,
                    hydrogen_deliveries=deliveries)

    def _reserve_mobile_visit(self, flight, kind, quantity, gate, ready, assignment, forced=None,
                              continuation=False):
        """Select the earliest predicted completion, respecting known truck assignments."""
        trucks = [t for t in self.trucks.values() if t["kind"] is kind
                  and t["spec"].capacity + 1e-8 >= quantity]
        actual = self.planner.actual.get(flight.index)
        request = getattr(actual, "preassigned_truck_requests", {}).get(kind)
        if request is not None and request.released_min is None and not continuation:
            forced = request.preassigned_truck.truck_id
        if forced is not None:
            trucks = [t for t in trucks if t["id"] == forced]
        if not trucks:
            raise ValueError(f"No forecast {kind.value} provider can serve {flight.info.id}")

        # Compare candidate trucks on separate copies of the calendar.
        choices = []
        for option in sorted(trucks, key=lambda item: item["id"]):
            trial = self.clone()
            job = trial._reserve_mobile_on_truck(flight, kind, quantity, gate,
                                                 ready, assignment, option["id"])
            choices.append((job["released_min"], job["wait_min"], option["id"], trial, job))
        _, _, _, best, job = min(choices, key=lambda item: item[:3])
        for name in ("trucks", "trailers", "depot_bays", "refill_bays", "slots", "seeded", "jobs", "active_releases"):
            setattr(self, name, getattr(best, name))
        return job

    def _reserve_mobile_on_truck(self, flight, kind, quantity, gate, ready, assignment, truck_id):
        truck = self.trucks[truck_id]
        dispatched = max(self.now, assignment, truck["free"])
        parking = self.planner.env.fuel_truck_fleet.platform_parking_id
        if truck["location"] != parking and assignment > truck["free"] + 1e-8:
            dispatched = max(dispatched, truck["free"] + self.travel(truck["location"], parking))
            truck["location"] = parking
        if truck["stock"] + 1e-8 < quantity:
            dispatched = self.replenish(truck, dispatched)
        fleet = self.planner.env.fuel_truck_fleet
        outbound_route = fleet.route(truck["location"], gate.service_node)
        arrived = dispatched + outbound_route.duration_min
        start = max(ready, arrived)
        duration = (quantity / truck["spec"].delivery_rate_per_min
                    if kind is EnergyServiceType.HYDROGEN else
                    self.planner.transfer_duration(flight, kind, truck["spec"].delivery_rate_per_min))
        overhead = self.planner.hydrogen_overhead() if kind is EnergyServiceType.HYDROGEN else 0.0
        release = start + overhead + duration
        delivered = (quantity if kind is EnergyServiceType.HYDROGEN else
                     self.planner.transfer_quantity(flight, kind, truck["spec"].delivery_rate_per_min))
        truck["stock"] -= delivered
        if truck["trailer"] is not None:
            self.trailers[truck["trailer"]]["stock"] = truck["stock"]
        truck["commitments"].append((flight.info.eta, release))
        return_destination = (truck["spec"].depot_id
            if truck["stock"] <= truck["spec"].capacity * truck["spec"].replenish_below_fraction + 1e-8
            else parking)
        return_route = fleet.route(gate.service_node, return_destination)
        self.return_after_service(truck, gate.service_node, release)
        job = dict(index=flight.index, energy_type=kind.value, provider_id=truck["id"],
            gate_id=gate.gate_id, assignment_min=assignment, ready_min=ready,
            start_min=start, released_min=release, transfer_duration_min=duration,
            wait_min=max(0.0, start-ready), provider_available_min=truck["free"],
            requested_quantity=quantity, predicted_delivered_quantity=delivered)
        job["_road_movements"] = [
            dict(start=dispatched, end=arrived, nodes=set(outbound_route.nodes),
                 edges=set(zip(outbound_route.nodes, outbound_route.nodes[1:]))),
            dict(start=release, end=release + return_route.duration_min,
                 nodes=set(return_route.nodes),
                 edges=set(zip(return_route.nodes, return_route.nodes[1:]))),
        ]
        self.jobs.append(job)
        return job

    def reserve_fixed(self, flight, gate, ready, assignment):
        key = "charger-" + gate.gate_id
        start = max(ready, self.slots.get(key, self.now))
        power = gate.fixed_charging_power_for(flight.info)
        duration = self.planner.charging_duration(flight, power)
        end = start + duration
        self.slots[key] = end
        job = dict(index=flight.index, energy_type="electric", provider_id=key,
            gate_id=gate.gate_id, assignment_min=assignment, ready_min=ready,
            start_min=start, released_min=end, transfer_duration_min=duration,
            wait_min=start-ready, provider_available_min=end)
        self.jobs.append(job)
        return job

    def reserve_remote(self, flight, gate, ready, assignment):
        airport = self.planner.airport
        remote = airport.remote_h2_stand
        outward = self.planner.route(gate.network_node, remote.network_node)
        back = self.planner.route(remote.network_node, gate.network_node)
        reserved = max(ready, self.slots["remote-h2"])
        start = reserved + outward.duration_min
        transfer = flight.info.hydrogen_required_kg / airport.remote_h2_rate_per_min
        serviced = start + self.planner.hydrogen_overhead() + transfer
        exit_node = airport.remote_exit_node
        try:
            exit_index = back.nodes.index(exit_node)
        except ValueError as error:
            raise ValueError(f"Forecast RH1 return route must clear {exit_node}") from error
        clearance = sum(back.edge_durations_min[:exit_index])
        release = serviced + clearance
        self.slots["remote-h2"] = release
        job = dict(index=flight.index, energy_type="hydrogen", provider_id="remote-h2",
            gate_id=gate.gate_id, assignment_min=assignment, ready_min=ready,
            start_min=start, released_min=release, transfer_duration_min=transfer,
            service_end_min=serviced, return_end_min=serviced+back.duration_min,
            outbound_start_min=reserved, wait_min=reserved-ready, provider_available_min=release)
        self.jobs.append(job)
        return job


class GatePlanner:
    """Assign gates greedily in chronological order."""

    def __init__(self, env, settings, flights):
        self.env, self.airport = env, env.airport
        self.settings = parse_gate_planning(settings)
        self.policy = self.settings["policy"]
        self.enabled = self.policy != "shortest_taxi"

        self.flights = {flight.index: flight for flight in flights}
        if self.enabled:
            for flight in self.flights.values():
                planned_block_time(flight)
        self.bookings, self.actual = {}, {}
        self.windows, self.plan_history, self.candidates, self.decisions = [], [], [], []
        self.resource_history = []
        self.current_window = None
        self._routes = {}

    def block_at(self, now):
        """Return minute bounds aligned to local simulation clock midnight."""
        start = self.env.start_time
        clock_offset = start.hour * 60 + start.minute + start.second / 60

        size = self.settings["planning_window_hours"] * 60
        beginning = math.floor((clock_offset + now + 1e-9) / size) * size - clock_offset
        return beginning, beginning + size

    def route(self, origin, destination):
        key = origin, destination

        if key not in self._routes:
            self._routes[key] = self.airport.calculate_route(origin, destination, ignore_active_safety=True)
        return self._routes[key]

    def charging_profile(self, flight, power_kw):
        info, cfg = flight.info, self.env.electric_charging_config

        return ElectricChargingProfile(capacity_kwh=info.battery_max_capacity,
            start_soc=flight.initial_soc / 100,
            quantity_kwh=info.electric_required_kwh,
            provider_power_kw=power_kw, max_c_rate=info.max_charge_c_rate,
            transition_soc=cfg["transition_soc"], max_target_soc=cfg["max_target_soc"],
            termination_c_rate=cfg["termination_c_rate"])

    def charging_duration(self, flight, power_kw):
        return self.charging_profile(flight, power_kw).duration_min

    def nominal_rate(self, info, kind, quantity):
        """Return the fastest compatible delivery rate for this forecast."""

        trucks = [truck for truck in self.env.fuel_truck_fleet.trucks
                  if truck.energy_type is kind and (kind is EnergyServiceType.HYDROGEN
                      or truck.settings.capacity + 1e-8 >= quantity)]
        if not trucks:
            raise ValueError(f"No nominal {kind.value} service for {info.id}")

        return max(truck.settings.delivery_rate_per_min for truck in trucks)

    def hydrogen_overhead(self):
        return sum(expected_duration(self.airport.hydrogen_safety["phase_durations_min"].get(phase, 0.0))
                   for phase in PHASES if phase != "refueling")

    def transfer_duration(self, flight, kind, rate):
        if kind is EnergyServiceType.ELECTRIC:
            return self.charging_profile(flight, rate * 60).duration_min
        quantity = (flight.info.hydrogen_required_kg if kind is EnergyServiceType.HYDROGEN
                    else flight.info.saf_required_kg)
        return quantity / rate

    def transfer_quantity(self, flight, kind, rate):
        if kind is EnergyServiceType.ELECTRIC:
            return self.charging_profile(flight, rate * 60).planned_delivered_kwh
        return (flight.info.hydrogen_required_kg if kind is EnergyServiceType.HYDROGEN
                else flight.info.saf_required_kg)

    def hydrogen_handling_durations(self, flight):
        turnaround = self.env.turnaround_config
        profile_code = handling_profile_code(
            turnaround, flight.info.code, getattr(flight.info, "model", "")
        )
        passenger = turnaround["hydrogen_passenger_by_code"][profile_code]
        pre = expected_duration(passenger["passenger_deboarding"])
        post = expected_duration(passenger["passenger_boarding"])
        profile = turnaround.get("hydrogen_ground_tasks_by_code", {}).get(profile_code)
        if profile is not None:
            mean_profile = {key: expected_duration(spec) for key, spec in profile.items()}
            blocks = hydrogen_ground_blocks(mean_profile, pre, post)
            pre, post = (max(finish for _, _, finish in block) for block in blocks)
        return pre, post + expected_duration(turnaround.get("remaining_operations_time_min", 0.0))

    def energy_offset(self, flight, kind=None, gate=None):
        if flight.info.type == "Hydrogen":
            return self.hydrogen_handling_durations(flight)[0]
        profile_code = handling_profile_code(
            self.env.turnaround_config, flight.info.code, getattr(flight.info, "model", "")
        )
        duration = self.env.turnaround_config["parallel_handling_by_code"][profile_code]["stairs_attach_min"]
        if kind is EnergyServiceType.SAF and flight.info.electric_required_kwh > 0:
            if service_scenario(self.env, "electric") == "remote":
                power = gate.fixed_charging_power_for(flight.info)
            else:
                power = self.nominal_rate(flight.info, EnergyServiceType.ELECTRIC,
                                          flight.info.electric_required_kwh) * 60
            duration += self.charging_duration(flight, power)
        return duration

    def resource_calendar(self, existing=(), exclude=None, before=None):
        """Replay committed earlier work into a fresh, observed-state snapshot."""
        calendar = ResourceForecast(self)
        now = float(self.env.now())
        before = now if before is None else before
        gates = {gate.gate_id: gate for gate in self.airport.gates}
        for booking in sorted(existing, key=lambda row: (row["eta_min"], row["index"])):
            index = booking["index"]
            if index == exclude or booking["eta_min"] > before + 1e-8:
                continue
            flight = self.flights[index]
            actual = self.actual.get(index)
            if actual is not None and actual.assigned_gate is None:
                continue
            previous_end = None
            replayed = set()
            for job in booking.get("resource_requests", []):
                key = index, job["energy_type"]
                kind = EnergyServiceType(job["energy_type"])
                if kind in replayed:
                    continue
                replayed.add(kind)
                request = getattr(actual, "preassigned_truck_requests", {}).get(kind)
                if kind is EnergyServiceType.HYDROGEN and job["provider_id"] != "remote-h2":
                    committed = [r for r in self.env.fuel_truck_fleet.requests
                        if r.aircraft is actual and r.energy_type is kind
                        and (r.service_completed or (r.truck is not None and r.truck.mission is r))]
                    quantity = max(0.0, flight.info.hydrogen_required_kg - sum(r.quantity for r in committed))
                    previous_end = max([now, calendar.active_releases.get(key, now)]
                        + [r.released_min for r in committed if r.released_min is not None])
                    if quantity > 1e-8:
                        gate = gates[job["gate_id"]]
                        ready = max(previous_end, job["ready_min"])
                        if actual is not None and actual.gate_arrival_time is not None:
                            ready = max(previous_end, actual.gate_arrival_time
                                        + self.energy_offset(flight, kind, gate))
                        # Keep the assigned truck for an already allocated follow-up delivery.
                        pending = (request is not None and request.released_min is None
                                   and not any(r is request for r in committed))
                        forced = (request.preassigned_truck.truck_id if pending else
                                  None if committed else job["provider_id"])
                        previous_end = calendar.reserve_mobile(
                            flight, kind, quantity, gate, ready,
                            previous_end if committed else max(now, job["assignment_min"]),
                            forced=forced,
                            continuation=bool(committed))["released_min"]
                    calendar.active_releases[key] = previous_end
                    continue
                if request is not None and request.released_min is not None:
                    previous_end = request.released_min
                    continue
                if key in calendar.seeded:
                    previous_end = calendar.active_releases.get(key, previous_end)
                    continue
                gate = gates[job["gate_id"]]
                ready = max(now, job["ready_min"])
                assignment = max(now, job["assignment_min"])
                if actual is not None:
                    arrived = getattr(actual, "gate_arrival_time", None)
                    if arrived is None:
                        assigned = getattr(actual, "gate_assignment_time", None)
                        arrived = (now if assigned is None else assigned) + self.route(
                            self.airport.arrival_runway_configuration, gate.network_node).duration_min
                    ready = arrived + self.energy_offset(flight)
                    handling = getattr(actual, "parallel_turnaround", None)
                    if handling and handling.get("stairs_attached_min") is not None:
                        ready = handling["stairs_attached_min"]
                    if kind is EnergyServiceType.SAF and flight.info.electric_required_kwh > 0:
                        ready = max(ready, previous_end if previous_end is not None else ready)
                    ready, assignment = max(now, ready), now
                if job["provider_id"] == "remote-h2":
                    visits = [visit for visit in self.airport.remote_visits if actual is not None
                              and visit["aircraft_key"] == actual.result_key]
                    if visits and visits[-1]["released_min"] is not None:
                        visit = visits[-1]
                        previous_end = visit["home_return_min"]
                        if previous_end is None:
                            previous_end = visit["departed_min"] + self.route(
                                self.airport.remote_h2_stand.network_node, gate.network_node).duration_min
                        calendar.active_releases[key] = previous_end
                        continue
                    reserved = calendar.reserve_remote(flight, gate, ready, assignment)
                    previous_end = reserved["return_end_min"]
                elif job["provider_id"].startswith("charger-"):
                    records = getattr(self.env.results, "energy_services", [])
                    observed = next((row for row in reversed(records) if actual is not None
                        and row["aircraft_key"] == actual.result_key and row["energy_type"] == "electric"), None)
                    if observed is not None and observed["transfer_end_min"] is not None:
                        previous_end = observed["service_end_min"] or observed["transfer_end_min"]
                        calendar.active_releases[key] = previous_end
                        continue
                    if observed is not None and observed["transfer_start_min"] is not None:
                        power = gate.fixed_charging_power_for(flight.info)
                        previous_end = max(now + self.settings["overrun_buffer_min"],
                            observed["transfer_start_min"] + self.charging_duration(flight, power))
                        calendar.slots[job["provider_id"]] = previous_end
                        calendar.active_releases[key] = previous_end
                    else:
                        previous_end = calendar.reserve_fixed(flight, gate, ready, assignment)["released_min"]
                else:
                    quantity = {EnergyServiceType.SAF: flight.info.saf_required_kg,
                                EnergyServiceType.HYDROGEN: flight.info.hydrogen_required_kg,
                                EnergyServiceType.ELECTRIC: flight.info.electric_required_kwh}[kind]
                    previous_end = calendar.reserve_mobile(flight, kind, quantity, gate, ready, assignment,
                                            forced=job["provider_id"])["released_min"]
        return calendar

    def taxi_windows(self, route, start, movement):
        windows = []

        for a, b, duration in zip(route.nodes, route.nodes[1:], route.edge_durations_min):
            end = start + duration
            windows.append(dict(start=start, end=end, nodes={a, b}, movement=movement))
            start = end
        return windows

    def estimate(self, flight, gate, reserved, resources=None, inbound_route=None):
        """Forecast service on a copy of the gate's resource calendar."""

        info = flight.info
        inbound = inbound_route or self.route(self.airport.arrival_runway_configuration, gate.network_node)
        outbound = self.route(gate.network_node, self.airport.departure_runway_configuration)
        shadow = (resources if resources is not None else self.resource_calendar(
            self.existing_forecasts(exclude=flight.index), exclude=flight.index, before=reserved)).clone()
        first_job = len(shadow.jobs)

        arrived = reserved + inbound.duration_min
        taxi = self.taxi_windows(inbound, reserved, "taxi-in")
        phases, operations, cycles = [], [], []

        if info.type == "Hydrogen":
            pre_fuel, post_fuel = self.hydrogen_handling_durations(flight)
            pre_fuel_end = arrived + pre_fuel
            operations.append(dict(gate=gate.gate_id, start=arrived, end=pre_fuel_end))
            ready, service_gate = pre_fuel_end, gate

            if info.hydrogen_required_kg > 0:
                cfg = self.airport.hydrogen_safety

                if service_scenario(self.env, "hydrogen") == "remote":
                    service_gate = self.airport.remote_h2_stand
                    to_remote = self.route(gate.network_node, service_gate.network_node)
                    back = self.route(service_gate.network_node, gate.network_node)

                    job = shadow.reserve_remote(flight, gate, pre_fuel_end, reserved)
                    taxi += self.taxi_windows(to_remote, job["outbound_start_min"], "remote-h2-out")
                    end = job["service_end_min"]
                    taxi += self.taxi_windows(back, end, "remote-h2-return")
                    ready = job["return_end_min"]

                else:
                    job = shadow.reserve_mobile(flight, EnergyServiceType.HYDROGEN,
                                                info.hydrogen_required_kg, gate, pre_fuel_end, reserved)
                    end = job["released_min"]
                    ready = end

                # Forecast one safety cycle per mobile delivery.
                deliveries = job.get("hydrogen_deliveries", [job])
                for delivery in deliveries:
                    tick = delivery["start_min"]
                    for phase in PHASES:
                        length = (delivery["transfer_duration_min"] if phase == "refueling"
                                  else expected_duration(cfg["phase_durations_min"].get(phase, 0.0)))
                        diameter = cfg["refueling_diameter_m"] if phase == "refueling" else cfg["outer_diameter_m"]
                        nodes, gates = self.airport.safety_footprint(service_gate, diameter)
                        road_nodes, road_edges = road_safety_footprint(self.airport, service_gate, diameter)
                        road = road_access_metrics(self.airport, service_gate, diameter)
                        phases.append(dict(start=tick, end=tick+length, nodes=set(nodes),
                                           gates={g.gate_id for g in gates}, phase=phase,
                                           service_nodes=road_nodes, service_edges=road_edges,
                                           service_access_fraction=road["fraction"],
                                           service_access_blocked_pairs=road["blocked_access_pairs"],
                                           service_access_total_pairs=road["total_access_pairs"]))
                        tick += length

                    nodes, gates = self.airport.safety_footprint(service_gate,
                        max(cfg["outer_diameter_m"], cfg["refueling_diameter_m"]))
                    cycles.append(dict(start=delivery["start_min"], end=tick,
                        resources={('node', n) for n in nodes} | {('gate', g.gate_id) for g in gates}))

            board_start = ready
            ready += post_fuel
            operations.append(dict(gate=gate.gate_id, start=board_start, end=ready))
            ready_without_wait = ready - sum(job["wait_min"] for job in shadow.jobs[first_job:])

        else:
            profile_code = handling_profile_code(self.env.turnaround_config, info.code, info.model)
            handling = self.env.turnaround_config["parallel_handling_by_code"][profile_code]
            energy_end = arrived + handling["stairs_attach_min"]
            energy_without_wait = energy_end
            for kind, quantity in ((EnergyServiceType.ELECTRIC, info.electric_required_kwh),
                                   (EnergyServiceType.SAF, info.saf_required_kg)):
                if quantity <= 0:
                    continue

                if kind is EnergyServiceType.ELECTRIC:
                    job = (shadow.reserve_fixed(flight, gate, energy_end, reserved)
                           if service_scenario(self.env, "electric") == "remote" else
                           shadow.reserve_mobile(flight, kind, quantity, gate, energy_end, reserved))

                else:
                    job = shadow.reserve_mobile(flight, kind, quantity, gate, energy_end, reserved)
                energy_end = job["released_min"]
                energy_without_wait += job["transfer_duration_min"]

            ready = max(arrived + expected_duration(handling["critical_path_total_min"]), energy_end)
            ready_without_wait = max(arrived + expected_duration(handling["critical_path_total_min"]), energy_without_wait)
            operations.append(dict(gate=gate.gate_id, start=arrived, end=ready))

        departed = max(ready, info.etd - outbound.duration_min)
        taxi += self.taxi_windows(outbound, departed, "taxi-out")

        jobs = shadow.jobs[first_job:]
        resource_wait = sum(job["wait_min"] for job in jobs)
        # Charge the resource score only for time that extends readiness.
        return dict(index=flight.index, aircraft_id=str(info.id), aircraft_type=info.type,
            aircraft_model=info.model,
            handling_profile_code=handling_profile_code(self.env.turnaround_config, info.code, info.model),
            aircraft_code=info.code, gate_id=gate.gate_id, eta_min=info.eta, etd_min=info.etd,
            reservation_start_min=reserved, gate_arrival_min=arrived,
            ideal_turnaround_min=ready_without_wait-arrived, predicted_turnaround_min=ready-arrived,
            service_ready_min=ready,
            predicted_block_time_min=departed+outbound.duration_min-info.eta,
            gate_departure_min=departed, runway_departure_min=departed+outbound.duration_min,
            planned_gate_wait_min=max(0.0, reserved-info.eta),
            predicted_departure_delay_min=max(0.0, departed+outbound.duration_min-info.etd),
            taxi_min=sum(window["end"]-window["start"] for window in taxi),
            predicted_resource_wait_min=resource_wait,
            predicted_resource_delay_min=max(0.0, ready-ready_without_wait),
            resource_wait_saf_min=sum(j["wait_min"] for j in jobs if j["energy_type"] == "saf"),
            resource_wait_hydrogen_min=sum(j["wait_min"] for j in jobs if j["energy_type"] == "hydrogen"),
            resource_wait_electric_min=sum(j["wait_min"] for j in jobs if j["energy_type"] == "electric"),
            resource_requests=jobs, _resource_state=shadow,
            truck_movements=[movement for job in jobs for movement in job.get("_road_movements", ())],
            phases=phases, cycles=cycles, taxi=taxi, operations=operations)

    def safety_exposure(self, candidate, other):
        """Calculate predicted minutes of safety-zone interference."""
        exposure = 0.0
        margin = self.settings["safety_buffer_min"]

        for source, target in ((candidate, other), (other, candidate)):
            for phase in source["phases"]:
                interval = phase["start"], phase["end"]

                for movement in target["taxi"]:
                    if phase["nodes"] & movement["nodes"]:
                        exposure += overlap(interval, (movement["start"], movement["end"]), margin)

                for operation in target["operations"]:
                    if operation["gate"] in phase["gates"]:
                        exposure += overlap(interval, (operation["start"], operation["end"]), margin)

        for first in candidate["cycles"]:
            for second in other["cycles"]:
                if first["resources"] & second["resources"]:
                    exposure += overlap((first["start"], first["end"]),
                                        (second["start"], second["end"]), margin)
        return exposure

    def road_exposure(self, candidate, other):
        """Predicted time when either aircraft's zone intersects the other's trucks."""
        # Merge road exposure intervals within each phase.
        exposure = 0.0
        margin = self.settings["safety_buffer_min"]
        for source, target in ((candidate, other), (other, candidate)):
            for phase in source.get("phases", ()):
                if phase["end"] <= phase["start"]:
                    continue
                impacts = []
                for movement in target.get("truck_movements", ()):
                    if (phase.get("service_nodes", set()) & movement["nodes"]
                            or phase.get("service_edges", set()) & movement["edges"]):
                        impacts.append((max(phase["start"] - margin, movement["start"]),
                                        min(phase["end"] + margin, movement["end"])))
                exposure += sum(end - start for start, end in merged_intervals(impacts))
        return exposure

    def existing_forecasts(self, exclude=None):
        now = float(self.env.now())
        resource_ends = {}
        if getattr(self.env, "fuel_truck_fleet", None) is not None:
            resources = self.resource_calendar(self.bookings.values(), exclude=exclude, before=now)
            for (index, _), end in resources.active_releases.items():
                resource_ends[index] = max(resource_ends.get(index, 0.0), end)
            for job in resources.jobs:
                end = job.get("return_end_min", job["released_min"])
                resource_ends[job["index"]] = max(resource_ends.get(job["index"], 0.0), end)

        for index, booking in self.bookings.items():
            if index == exclude:
                continue
            actual = self.actual.get(index)
            if actual is not None:
                if actual.gate_departure_time is not None:
                    continue

                if actual.assigned_gate is not None:
                    result = deepcopy(booking)
                    result["gate_id"] = actual.assigned_gate.gate_id
                    if getattr(actual, "gate_arrival_time", None) is not None:
                        result["gate_arrival_min"] = actual.gate_arrival_time
                    if actual.service_finish_time is not None:
                        out_time = self.route(actual.assigned_gate.network_node,
                                              self.airport.departure_runway_configuration).duration_min
                        result["gate_departure_min"] = max(now, actual.service_finish_time,
                                                          actual.info.etd-out_time)

                    else:
                        arrived = getattr(actual, "gate_arrival_time", None)
                        end = (now if arrived is None else arrived) + booking.get("ideal_turnaround_min", 0.0)
                        if index in resource_ends:
                            end = max(end, resource_ends[index])
                            flight = self.flights[index]
                            if flight.info.type == "Hydrogen":
                                end = max(end, resource_ends[index]
                                          + self.hydrogen_handling_durations(flight)[1])
                        etd = getattr(getattr(actual, "info", None), "etd", 0.0)
                        if etd:
                            end = max(end, etd - self.route(actual.assigned_gate.network_node,
                                self.airport.departure_runway_configuration).duration_min)
                        result["gate_departure_min"] = max(end, now + self.settings["overrun_buffer_min"])
                    for cycle in getattr(self.airport, "safety_cycles", ()):
                        if cycle.aircraft is actual:
                            until = now + self.settings["overrun_buffer_min"]
                            result["phases"] = [phase for phase in result["phases"]
                                                if phase["start"] >= until]
                            road = road_access_metrics(self.airport, cycle.gate,
                                                       getattr(cycle, "diameter_m", 0.0))
                            result["phases"].append(dict(start=now, end=until,
                                nodes=set(cycle.nodes), gates={g.gate_id for g in cycle.gates},
                                service_nodes=set(cycle.service_nodes),
                                service_edges=set(cycle.service_edges),
                                service_access_fraction=road["fraction"],
                                service_access_blocked_pairs=road["blocked_access_pairs"],
                                service_access_total_pairs=road["total_access_pairs"],
                                phase="observed_" + cycle.phase))
                            result["cycles"] = [dict(start=now, end=until,
                                                     resources=set(cycle.resources))]
                    yield result
                    continue

            if booking["gate_departure_min"] >= now:
                yield booking

    def stand_conflict(self, first, second):
        """Check occupancy of the same stand or of an E9X clearance buffer."""
        return first["gate_id"] == second["gate_id"] or self.airport.e9x_buffer_conflict(
            first["gate_id"], first.get("aircraft_model", ""),
            second["gate_id"], second.get("aircraft_model", ""),
        )

    def next_free_start(self, flight, gate, existing, now, resources=None):
        """Keep stand-occupancy calendars conflict-free, even across windows."""

        start = max(now, flight.info.eta)
        while True:
            candidate = self.estimate(flight, gate, start, resources=resources)

            conflicts = [other for other in existing if self.stand_conflict(candidate, other)
                         and overlap((start, candidate["gate_departure_min"]+self.settings["gate_buffer_min"]),
                                     (other["reservation_start_min"], other["gate_departure_min"]+
                                      self.settings["gate_buffer_min"])) > 1e-9]

            if not conflicts:
                return candidate

            start = max(other["gate_departure_min"]+self.settings["gate_buffer_min"] for other in conflicts)

    def score(self, flight, candidate, existing, recovery=False):
        """Combine the six gate costs into a candidate score."""
        safety = sum(self.safety_exposure(candidate, other) for other in existing)
        road_access = sum((phase["end"] - phase["start"]) * phase.get("service_access_fraction", 0.0)
                          for phase in candidate["phases"])
        road_conflicts = sum(self.road_exposure(candidate, other) for other in existing)
        road_total = road_access + road_conflicts
        blocked_nodes = {node for phase in candidate["phases"]
                         for node in phase.get("service_nodes", ())}
        blocked_edges = {tuple(sorted(edge)) for phase in candidate["phases"]
                         for edge in phase.get("service_edges", ())}

        future = sum(overlap((candidate["reservation_start_min"], candidate["gate_departure_min"]+
                             self.settings["gate_buffer_min"]),
                            (other["reservation_start_min"], other["gate_departure_min"]))
                     for other in existing if self.stand_conflict(candidate, other))
        gate = next(g for g in self.airport.gates if g.gate_id == candidate["gate_id"])
        charger = 0.0
        preservation_reason = ''

        if (service_scenario(self.env, "electric") == "remote" and gate.fixed_charger
                and flight.info.electric_required_kwh == 0):
            charger = 1.0
            preservation_reason = 'fixed_charger'

        # Include the shared E9X buffer when checking pending bookings.
        if (service_scenario(self.env, 'electric') == 'remote'
                and gate.gate_id == getattr(self.airport, 'e9x_buffer_gate_id', None)
                and any(getattr(item.info, 'model', '') == ELYSIAN_E9X
                    and (index not in getattr(self, 'actual', {}) or
                         getattr(self.actual[index], 'gate_departure_time', None) is None)
                    for index,item in getattr(self, 'flights', {}).items())):
            charger = 1.0
            preservation_reason = 'elysian_clearance_buffer'

        block_time = planned_block_time(flight)
        charger_minutes = charger * max(0.0,
            candidate["gate_departure_min"] - candidate["gate_arrival_min"])

        raw = dict(gate_wait=candidate["planned_gate_wait_min"], taxi=candidate["taxi_min"],
                   hydrogen=safety, service_road=road_total, charger=charger,
                   resource=candidate["predicted_resource_delay_min"])
        value = 0.0
        for name, quantity in raw.items():
            normalised, outside = normalise_cost(quantity, name, self.settings, block_time)
            contribution = self.settings["score_weights"][name] * normalised
            candidate[name + "_outside_bounds"] = outside
            candidate[name + "_normalised"] = normalised
            candidate[name + "_score_contribution"] = contribution
            if name in TIME_SCORE_NAMES:
                candidate[name + "_fraction_unclipped"] = quantity / block_time
            value += contribution

        candidate.update(safety_exposure_min=safety, service_road_exposure_min=road_total,
                         service_road_access_exposure_min=road_access,
                         service_road_conflict_exposure_min=road_conflicts,
                         blocked_service_node_count=len(blocked_nodes),
                         blocked_service_edge_count=len(blocked_edges),
                         max_blocked_service_access_pairs=max(
                             (p.get("service_access_blocked_pairs", 0) for p in candidate["phases"]), default=0),
                         max_total_service_access_pairs=max(
                             (p.get("service_access_total_pairs", 0) for p in candidate["phases"]), default=0),
                         charger_preservation_indicator=charger,
                         charger_preservation_reason=preservation_reason,
                         charger_preservation_min=charger_minutes,
                         normalisation_block_time_min=block_time,
                         normalisation_reference="scheduled_eta_to_etd",
                         service_road_normalisation="scheduled_ground_time",
                         charger_normalisation="binary_fixed_infrastructure_only",
                         future_booking_overlap_min=future, score=value,
                         score_normalisation=self.settings["score_normalisation"])
        return value

    def plan_window(self):
        now = float(self.env.now())
        start, end = self.block_at(now)

        if self.current_window == start:
            return
        self.current_window = start
        window_id = len(self.windows) + 1

        eligible = [flight for flight in self.flights.values()
                    if (max(0.0, start) <= flight.info.eta < end and flight.info.eta >= now-1e-8)
                    or (flight.index in self.actual and self.actual[flight.index].assigned_gate is None
                        and self.actual[flight.index].gate_departure_time is None)]
        eligible = [flight for flight in eligible if not (flight.index in self.actual and self.actual[flight.index].assigned_gate is not None)]
        for flight in eligible:
            self.bookings.pop(flight.index, None)
        existing = list(self.existing_forecasts())
        resources = self.resource_calendar(existing, before=now)
        count = 0

        for flight in sorted(eligible, key=lambda f: (f.info.eta, f.index)):
            choices = []

            for gate in sorted(self.airport.gates, key=lambda g: g.gate_id):
                if self.airport.static_gate_reasons(flight.info, gate):
                    continue

                candidate = self.next_free_start(flight, gate, existing, now, resources)
                self.score(flight, candidate, existing)
                choices.append(candidate)
            if not choices:
                raise ValueError(f"No compatible planning gate for {flight.info.id}")

            if self.policy == "random":
                chosen = keyed_rng(self.env.seed, "four-hour-gates", start, flight.index).choice(choices)

            else:
                chosen = min(choices, key=lambda c: (c["score"], c["gate_id"]))

            chosen["planning_window_id"] = window_id
            resources = chosen.pop("_resource_state")
            self.bookings[flight.index] = chosen
            existing.append(chosen)
            self.resource_history.extend(dict(job, planning_window_id=window_id,
                planned_at_min=now, forecast_stage="window") for job in chosen["resource_requests"])

            for candidate in choices:
                self.candidates.append(self.public(candidate) | dict(planning_window_id=window_id,
                    planned_at_min=now, policy=self.policy, selected=candidate is chosen))
            self.plan_history.append(self.public(chosen) | dict(planned_at_min=now, policy=self.policy))

            actual = self.actual.get(flight.index)
            if actual is not None:
                actual.planned_gate_id = chosen["gate_id"]
            count += 1

        self.windows.append(dict(planning_window_id=window_id, policy=self.policy,
            planned_at_min=now, window_start_min=start, window_end_min=end, flights_planned=count))

    @staticmethod
    def public(record):
        return {key: value for key, value in record.items()
                if not key.startswith("_") and key not in
                ("phases", "cycles", "taxi", "operations", "resource_requests", "truck_movements")}

    def register(self, aircraft):
        if aircraft.schedule_index is None:
            return

        self.actual[aircraft.schedule_index] = aircraft

        if self.enabled:
            self.plan_window()  # Include arrivals at the planning-window boundary.

        booking = self.bookings.get(aircraft.schedule_index)
        aircraft.planned_gate_id = booking["gate_id"] if booking else None

    def choose_live(self, aircraft, gate_routes):
        """Recover using only currently free, compatible, safety-reachable gates."""

        if not gate_routes:
            aircraft.gate_assignment_reason = "no_currently_feasible_gate"
            return None, None
        flight = self.flights[aircraft.schedule_index]
        now = float(self.env.now())

        preferred = next(((g, r) for g, r in gate_routes if g.gate_id == aircraft.planned_gate_id), None)

        if self.policy == "random":
            chosen = preferred or keyed_rng(self.env.seed, "gate-recovery", flight.index,
                aircraft.gate_selection_checks).choice(sorted(gate_routes, key=lambda pair: pair[0].gate_id))
        else:
            existing = list(self.existing_forecasts(exclude=flight.index))
            resources = self.resource_calendar(existing, exclude=flight.index, before=now)
            ranks = []

            for gate, route in gate_routes:
                forecast = self.estimate(flight, gate, now, resources, inbound_route=route)
                value = self.score(flight, forecast, existing, recovery=True)
                ranks.append((value, gate.gate_id != aircraft.planned_gate_id, gate.gate_id, gate, route))

            _, _, _, gate, route = min(ranks, key=lambda item: item[:3])
            chosen = gate, route

        gate, route = chosen
        aircraft.gate_assignment_reason = ("planned_gate_available" if gate.gate_id == aircraft.planned_gate_id
                                           else "reassigned_for_live_availability_or_interference")
        return gate, route

    def planned_truck_id(self, aircraft, kind):
        """Return the truck booked for this aircraft in the current plan."""
        if not self.enabled or aircraft.schedule_index is None:
            return None
        booking = self.bookings.get(aircraft.schedule_index, {})
        return next((job["provider_id"] for job in booking.get("resource_requests", [])
                     if job["energy_type"] == kind.value and job["provider_id"] in
                     {truck.truck_id for truck in self.env.fuel_truck_fleet.trucks}), None)

    def allocated(self, aircraft, gate):
        if not self.enabled or aircraft.schedule_index is None:
            return

        now = float(self.env.now())
        existing = list(self.existing_forecasts(exclude=aircraft.schedule_index))
        resources = self.resource_calendar(existing, exclude=aircraft.schedule_index, before=now)
        inbound = self.airport.get_taxi_in_route(gate)
        record = self.estimate(self.flights[aircraft.schedule_index], gate, now, resources, inbound)
        self.score(self.flights[aircraft.schedule_index], record, existing, recovery=True)
        record.pop("_resource_state")
        previous = self.bookings.get(aircraft.schedule_index, {})
        record["planning_window_id"] = previous.get("planning_window_id")
        self.bookings[aircraft.schedule_index] = record
        self.resource_history.extend(dict(job, planning_window_id=record["planning_window_id"],
            planned_at_min=now, forecast_stage="allocated") for job in record["resource_requests"])

        self.decisions.append(dict(time_min=now, aircraft_key=aircraft.result_key,
            schedule_index=aircraft.schedule_index, aircraft_id=str(aircraft.info.id), policy=self.policy,
            planned_gate_id=aircraft.planned_gate_id, actual_gate_id=gate.gate_id,
            reassigned=gate.gate_id != aircraft.planned_gate_id, reason=aircraft.gate_assignment_reason))

    def export(self, directory, horizon):
        candidate_fields = [
            "index", "aircraft_id", "aircraft_type", "aircraft_model", "aircraft_code", "gate_id",
            "handling_profile_code",
            "eta_min", "etd_min", "reservation_start_min", "gate_arrival_min", "ideal_turnaround_min",
            "service_ready_min", "gate_departure_min", "runway_departure_min", "planned_gate_wait_min",
            "predicted_departure_delay_min", "taxi_min", "safety_exposure_min", "service_road_exposure_min",
            "service_road_access_exposure_min", "service_road_conflict_exposure_min",
            "blocked_service_node_count", "blocked_service_edge_count",
            "max_blocked_service_access_pairs", "max_total_service_access_pairs",
            "future_booking_overlap_min", "predicted_turnaround_min", "predicted_resource_wait_min",
            "predicted_block_time_min", "normalisation_block_time_min", "normalisation_reference",
            "predicted_resource_delay_min", "resource_wait_saf_min", "resource_wait_hydrogen_min",
            "resource_wait_electric_min", "charger_preservation_indicator", "charger_preservation_reason", "charger_preservation_min",
            *[name + "_fraction_unclipped" for name in TIME_SCORE_NAMES],
            *[name + "_normalised" for name in SCORE_WEIGHTS],
            *[name + "_score_contribution" for name in SCORE_WEIGHTS],
            *[name + "_outside_bounds" for name in SCORE_WEIGHTS],
            "score_normalisation", "service_road_normalisation", "charger_normalisation", "score", "planning_window_id", "planned_at_min", "policy"]

        write_csv(directory / "gate_planning_windows.csv", self.windows,
                  ["planning_window_id", "policy", "planned_at_min", "window_start_min", "window_end_min", "flights_planned"])

        write_csv(directory / "gate_plan.csv", self.plan_history, candidate_fields)
        write_csv(directory / "gate_plan_candidates.csv", self.candidates, candidate_fields+["selected"])
        resource_fields = ["index", "energy_type", "provider_id", "gate_id", "assignment_min", "ready_min",
            "start_min", "released_min", "transfer_duration_min", "wait_min", "provider_available_min",
            "requested_quantity", "predicted_delivered_quantity",
            "service_end_min", "return_end_min", "outbound_start_min", "planning_window_id",
            "planned_at_min", "forecast_stage"]
        write_csv(directory / "gate_resource_forecasts.csv", self.resource_history, resource_fields)

        write_csv(directory / "gate_reassignments.csv", self.decisions,
                  ["time_min", "aircraft_key", "schedule_index", "aircraft_id", "policy",
                   "planned_gate_id", "actual_gate_id", "reassigned", "reason"])

        latest = {row["index"]: row for row in self.plan_history}
        return dict(gate_assignment_policy=self.policy, gate_planning_windows=len(self.windows),
                    gate_plans_created=len(self.plan_history),
                    predicted_resource_wait_min=sum(row.get("predicted_resource_wait_min", 0.0) for row in latest.values()),
                    predicted_resource_delay_min=sum(row.get("predicted_resource_delay_min", 0.0) for row in latest.values()),
                    gate_reassignments=sum(row["reassigned"] for row in self.decisions),
                    predicted_safety_exposure_min=sum(row.get("safety_exposure_min", 0.0) for row in self.plan_history),
                    predicted_service_road_exposure_min=sum(row.get("service_road_exposure_min", 0.0) for row in self.plan_history))
