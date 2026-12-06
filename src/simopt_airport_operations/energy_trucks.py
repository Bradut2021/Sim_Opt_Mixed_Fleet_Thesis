"""Energy trucks, trailers and the truck fleet."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace
from datetime import timedelta

import salabim as sim

from .service_policy import service_scenario
from .service_roads import ServiceRoadUnavailableError
from .diagnostics import packed
from simopt_airport_operations.data_classes import (
    EnergyServiceType,
    TruckServiceRequest,
)
from simopt_airport_operations.results import observed_transfer, write_csv
from simopt_airport_operations.utils import input_text, parse_truck_fleet_settings


SERVICE_LABELS = {
    EnergyServiceType.SAF: "Conventional refueling",
    EnergyServiceType.HYDROGEN: "Hydrogen refueling",
    EnergyServiceType.ELECTRIC: "Electric recharging",
}


TRUCK_STATES = (
    "idle",
    "travel_out",
    "onsite_wait",
    "servicing",
    "travel_back",
    "travel_to_parking",
    "depot_queue",
    "replenishing",
    "trailer_wait",
    "trailer_swap",
    "safety_wait",
)


def operating_windows(start_time, horizon):
    """Observed portions of the local 09:00 to 21:00 shifts, in simulation minutes."""
    if start_time is None:
        return []
    opening = start_time.replace(hour=9, minute=0, second=0, microsecond=0)
    windows = []
    while (opening - start_time).total_seconds() / 60 < horizon:
        start = (opening - start_time).total_seconds() / 60
        left, right = max(0.0, start), min(horizon, start + 720)
        if right > left:
            windows.append((left, right))
        opening += timedelta(days=1)
    return windows


def truck_operating_metrics(events, windows):
    """Measure the share of observed shift time spent outside the idle state."""
    observed = sum(end - start for start, end in windows)
    idle = 0.0
    for event in events:
        if event["state"] == "idle":
            for start, end in windows:
                stop = end if event["end_min"] is None else min(end, event["end_min"])
                idle += max(0.0, stop - max(start, event["start_min"]))
    busy = observed - idle
    return dict(operating_window_observed_min=observed, operating_window_idle_min=idle,
                operating_window_busy_min=busy,
                operating_window_utilization_pct=100 * busy / observed if observed else None)


def inventory_amount(event, at_min):
    """Observe physical transfer, or an instantaneous stock exchange at a swap."""
    if event["direction"] in ("trailer_attachment", "trailer_detachment") or event.get("instantaneous"):
        return event["quantity"] if at_min >= event["start_min"] else 0.0
    return observed_transfer(event["quantity"], event["rate_per_min"],
                             event["start_min"], event["end_min"], at_min,
                             profile=event.get("_charging_profile"))


class FuelTrailer(sim.Component):
    """Track a detachable fuel trailer's stock and refill cycle."""

    def setup(self, trailer_id, energy_type, fleet, settings):
        self.trailer_id = trailer_id
        self.energy_type = energy_type
        self.fleet = fleet
        self.settings = settings
        self.capacity = settings.capacity
        self.truck = None
        self.refill_job = None
        self.inventory_events = []
        self._set_state("available")

    def _set_state(self, state):
        self.state = state

    def quantity_at(self, at_min):
        quantity = self.capacity
        for event in self.inventory_events:
            amount = inventory_amount(event, at_min)
            quantity += amount if event["direction"] == "replenishment" else -amount
        tolerance = 1e-8 * max(1.0, self.capacity)
        if not -tolerance <= quantity <= self.capacity + tolerance:
            raise RuntimeError(f"Inventory outside capacity on {self.trailer_id}: {quantity}")
        return min(self.capacity, max(0.0, quantity))

    @property
    def remaining_quantity(self):
        return self.quantity_at(float(self.env.now()))

    def start_refill(self):
        """A returned trailer becomes unavailable until its supply cycle ends."""
        if self.truck is not None or self.refill_job is not None:
            raise RuntimeError("Only detached trailers may start refilling")
        missing = self.capacity - self.remaining_quantity
        if missing <= 1e-8:
            self._set_state("available")
            self.fleet.notify_trailers(self.energy_type)
            return
        job = dict(refill_id=len(self.fleet.trailer_refills) + 1,
            trailer_id=self.trailer_id, energy_type=self.energy_type.value,
            depot_id=self.settings.depot_id, requested_min=float(self.env.now()),
            start_min=None, end_min=None, quantity_kg=missing,
            planned_duration_min=None, status="waiting_for_refill")
        self.refill_job = job
        self.fleet.trailer_refills.append(job)
        self._set_state("refill_queue")
        self.activate()

    def process(self):
        while True:
            if self.refill_job is None:
                self.passivate(mode="Trailer attached or ready at depot")
                continue
            job = self.refill_job
            bay = self.fleet.trailer_refill_bays[self.energy_type]
            # Acquire a supply slot before starting the trailer refill.
            self.request(bay, mode="Waiting for trailer refill/supply slot")
            try:
                options = self.settings.trailers
                missing = self.capacity - self.remaining_quantity
                duration = (options.offsite_refill_time_min if options.offsite_refill_time_min is not None
                            else missing / self.settings.depot_rate_per_min)
                job.update(start_min=float(self.env.now()), planned_duration_min=duration,
                           status="refilling")
                event = dict(direction="replenishment", quantity=missing,
                    rate_per_min=missing / duration if duration else 0.0,
                    instantaneous=duration == 0, start_min=job["start_min"], end_min=None)
                self.inventory_events.append(event)
                self._set_state("refilling")
                self.hold(duration, mode="Trailer off-site supply cycle" if options.offsite_refill_time_min is not None
                          else "Trailer depot refill")
                event["end_min"] = float(self.env.now())
                job.update(end_min=event["end_min"], status="complete")
            finally:
                self.release(bay)
            self.refill_job = None
            self._set_state("available")
            self.fleet.notify_trailers(self.energy_type)


class FuelTruck(sim.Component):
    """Dispatch one energy truck, track its inventory and replenish it at the depot."""

    def setup(self, truck_id, energy_type, fleet, settings):
        """Initialize the fuel truck state and configuration."""
        self.truck_id = truck_id
        self.energy_type = EnergyServiceType(energy_type)
        self.fleet = fleet
        self.settings = settings

        self.location = fleet.platform_parking_id

        self.mission = None
        self.replenishment = None
        self.trailer = None
        self.return_request = None

        self.inventory_events = []
        self.state_name = None
        self.state_events = []

        self._set_state("idle")

    def quantity_at(self, time):
        """Return the truck inventory at a given simulation time."""
        quantity = self.settings.initial_quantity

        for event in self.inventory_events:
            amount = inventory_amount(event, time)

            quantity += (
                amount if event["direction"] in ("replenishment", "trailer_attachment") else -amount
            )

        tolerance = 1e-8 * max(1.0, self.settings.capacity)

        if quantity < -tolerance or quantity > self.settings.capacity + tolerance:
            raise RuntimeError(f"Inventory outside capacity on {self.truck_id}: {quantity}")

        return min(self.settings.capacity, max(0.0, quantity))

    @property
    def remaining_quantity(self):
        """Return the truck's current remaining fuel or energy quantity."""
        return self.quantity_at(float(self.env.now()))

    def attach_trailer(self, trailer):
        """Attach one exclusively reserved trailer and record transferred stock."""
        if self.trailer is not None or trailer.truck not in (None, self):
            raise RuntimeError("Trailer is already attached to another tractor")
        self.trailer = trailer
        trailer.truck = self
        self.add_inventory_event("trailer_attachment", trailer.remaining_quantity, 0.0)
        trailer._set_state("attached")

    def detach_trailer(self):
        """Detach the trailer with its remaining fuel on board."""
        trailer = self.trailer
        if trailer is None:
            return None
        self.add_inventory_event("trailer_detachment", trailer.remaining_quantity, 0.0)
        self.trailer = None
        trailer.truck = None
        trailer.start_refill()
        return trailer

    @property
    def available(self):
        """Return whether the truck is currently available for assignment."""
        return (self.mission is None and self.return_request is None
                and self.replenishment is None and self.state_name == "idle")

    def _set_state(self, state, origin=None, destination=None):
        """Update the truck state and record the state transition."""
        if state not in TRUCK_STATES:
            raise ValueError(f"Unknown truck state {state}")

        now = float(self.env.now())

        if self.state_events:
            self.state_events[-1]["end_min"] = now

        req = self.mission or self.return_request

        self.state_events.append(
            dict(
                truck_id=self.truck_id,
                energy_type=self.energy_type.value,
                request_id=(req.request_id if req else None),
                aircraft_key=(req.aircraft.result_key if req else None),
                gate_id=(req.gate_id if req else None),
                state=state,
                location=self.location,
                origin=origin,
                destination=destination,
                start_min=now,
                end_min=None,
            )
        )

        self.state_name = state

    def assign(self, request):
        """Assign a compatible energy-service request to the truck."""
        if (
            not self.available
            or request.energy_type != self.energy_type
            or request.truck is not None
        ):
            raise RuntimeError("Truck/request assignment is incompatible or duplicated")

        if request.quantity > self.remaining_quantity + 1e-8:
            raise RuntimeError("Cannot dispatch a truck with insufficient inventory")

        self.mission = request
        request.truck = self
        request.trailer_id = self.trailer.trailer_id if self.trailer else None

        request.delivery_rate_per_min = self.settings.delivery_rate_per_min

        if request.transfer is not None:
            request.aircraft.prepare_energy_transfer(
                request.transfer, request.delivery_rate_per_min, self.truck_id, "truck"
            )

        request.dispatched_min = float(self.env.now())
        request.status = "dispatched"

        destination = request.aircraft.assigned_gate.service_node
        request.outbound_route = self.fleet.route(self.location, destination)

        self._set_state("travel_out", self.location, destination)

        request.assigned.set(True)

    @property
    def unit(self):
        """Return the inventory unit used by this truck."""
        return "kWh" if self.energy_type is EnergyServiceType.ELECTRIC else "kg"

    def add_inventory_event(
        self, direction, quantity, rate, request_id=None, replenishment_id=None, profile=None
    ):
        """Create an inventory transfer event for the truck."""
        event = dict(
            _charging_profile=profile,
            inventory_event_id=(len(self.fleet.inventory_events) + 1),
            truck_id=self.truck_id,
            trailer_id=self.trailer.trailer_id if self.trailer else None,
            energy_type=self.energy_type.value,
            quantity_unit=self.unit,
            direction=direction,
            request_id=request_id,
            replenishment_id=replenishment_id,
            quantity=quantity,
            rate_per_min=rate,
            start_min=float(self.env.now()),
            end_min=None,
        )

        if direction in {"trailer_attachment", "trailer_detachment"}:
            event["end_min"] = event["start_min"]

        self.inventory_events.append(event)
        self.fleet.inventory_events.append(event)

        return event

    def begin_transfer(self, request, task):
        """Start the truck's physical energy transfer to the aircraft."""
        if (
            self.mission is not request
            or request.arrived_min is None
            or request.service_start_min is not None
            or task != SERVICE_LABELS[self.energy_type]
        ):
            raise RuntimeError("Energy activity does not match the truck's active mission")

        if request.quantity > self.remaining_quantity + 1e-8:
            raise RuntimeError("Truck ran out before starting its reserved service")

        request.service_start_min = float(self.env.now())

        request.inventory_event = self.add_inventory_event(
            "delivery",
            request.quantity,
            (request.transfer or {}).get("effective_rate_per_min", request.delivery_rate_per_min),
            request_id=request.request_id,
            profile=(request.transfer or {}).get("_charging_profile"),
        )
        if self.trailer is not None:
            self.trailer.inventory_events.append(request.inventory_event)

        request.status = "servicing"
        self._set_state("servicing")

    def end_transfer(self, request):
        """Finish the truck's physical energy transfer."""
        if self.mission is not request or request.inventory_event is None:
            raise RuntimeError("Cannot finish an unstarted truck transfer")

        request.service_end_min = float(self.env.now())

        request.inventory_event["end_min"] = request.service_end_min

        request.status = "awaiting_release"
        self._set_state("onsite_wait")

    def schedule_replenishment(self, reason, trigger_request_id=None):
        """Schedule a return to the depot for replenishment."""
        if not self.available:
            raise RuntimeError("Only an idle unallocated vehicle can return to replenish")

        missing = self.settings.capacity - self.remaining_quantity

        if missing <= 1e-8 and (self.settings.trailers is None or self.trailer is not None):
            return False

        event = dict(
            replenishment_id=(len(self.fleet.replenishments) + 1),
            truck_id=self.truck_id,
            energy_type=self.energy_type.value,
            quantity_unit=self.unit,
            depot_id=self.settings.depot_id,
            reason=reason,
            trigger_request_id=trigger_request_id,
            requested_min=float(self.env.now()),
            depot_arrival_min=None,
            start_min=None,
            end_min=None,
            quantity=missing,
            rate_per_min=(self.settings.depot_rate_per_min),
            status="returning_to_depot",
            replenishment_mode="trailer_swap"
            if self.settings.trailers
            else "integrated_inventory_refill",
            old_trailer_id=self.trailer.trailer_id if self.trailer else None,
            new_trailer_id=None,
            replacement_stock_kg=None,
        )
        if self.settings.trailers:
            event["quantity"] = 0.0

        self.replenishment = event
        self.fleet.replenishments.append(event)

        self._set_state("travel_back", self.location, self.settings.depot_id)

        return True

    def replenish(self, return_request=None):
        """Return to the depot and restore the truck inventory."""
        event = self.replenishment

        self.drive_route(
            self.fleet.route(self.location, self.settings.depot_id),
            "replenishment",
            request=return_request,
            replenishment_id=event["replenishment_id"],
        )

        event["depot_arrival_min"] = float(self.env.now())
        event["status"] = "depot_queue"
        if return_request is not None:
            return_request.return_arrival_min = event["depot_arrival_min"]
            return_request.depot_arrival_min = event["depot_arrival_min"]

        if self.settings.trailers is not None:
            self.swap_at_depot(event)
            if return_request is not None:
                return_request.replenishment_start_min = event["start_min"]
            self.replenishment = None
            self._set_state("idle")
            return

        self._set_state("depot_queue")

        depot = self.fleet.depots[self.energy_type]
        self.request(depot, mode="Waiting for depot replenishment bay")

        try:
            event["start_min"] = float(self.env.now())
            event["status"] = "replenishing"
            if return_request is not None:
                return_request.replenishment_start_min = event["start_min"]

            event["quantity"] = self.settings.capacity - self.remaining_quantity

            inventory = self.add_inventory_event(
                "replenishment",
                event["quantity"],
                event["rate_per_min"],
                replenishment_id=(event["replenishment_id"]),
            )

            self._set_state("replenishing")

            duration = event["quantity"] / event["rate_per_min"]

            self.hold(duration, mode="Depot refill/recharge")

            event["end_min"] = float(self.env.now())
            inventory["end_min"] = event["end_min"]
            event["status"] = "complete"

        finally:
            self.release(depot)

        self.replenishment = None
        self._set_state("idle")

    def return_to_platform(self, request=None):
        """Drive to platform parking before marking the vehicle available."""
        destination = self.fleet.platform_parking_id
        if self.location != destination:
            self._set_state("travel_to_parking", self.location, destination)
            self.drive_route(self.fleet.route(self.location, destination),
                             "platform_return", request=request)
        if request is not None:
            request.return_arrival_min = float(self.env.now())
        self._set_state("idle")

    def dispatch_or_park(self):
        """Dispatch from a reached depot/parking, otherwise wait at the platform."""
        self.fleet.dispatch(current_truck=self)
        if self.available and self.location != self.fleet.platform_parking_id:
            self.return_to_platform()
            self.fleet.dispatch(current_truck=self)

    def finish_service_return(self, request):
        """Complete the mandatory return before this truck can accept another job."""
        self.mission = None
        self._set_state("idle")
        remaining = self.remaining_quantity
        pending = self.fleet.next_request(self)
        if pending is None:
            pending = self.fleet.next_request(self, require_gate=False)
        reason = None
        if remaining <= 1e-8:
            reason = "empty_after_service"
        elif pending is not None and remaining + 1e-8 < pending.quantity:
            reason = "insufficient_for_next_preassigned_request"
        elif remaining <= self.settings.capacity * self.settings.replenish_below_fraction + 1e-8:
            reason = "below_threshold_after_service"

        needs_depot = reason is not None and self.schedule_replenishment(
            reason, pending.request_id if pending is not None else None)
        self.return_request = request
        request.return_start_min = float(self.env.now())
        request.return_reason = reason if needs_depot else "sufficient_stock_after_service"
        request.return_destination = self.settings.depot_id if needs_depot else self.fleet.platform_parking_id
        request.status = "returning_to_depot" if needs_depot else "returning_to_platform"
        if needs_depot:
            self._set_state("travel_back", self.location, self.settings.depot_id)
            self.replenish(return_request=request)
        else:
            self.return_to_platform(request)

        # Release the aircraft before the truck returns to base.
        request.cycle_end_min = float(self.env.now())
        request.status = "complete" if request.service_completed else "failed"
        self.return_request = None
        self._set_state("idle")

    def process(self):
        """Execute the truck's service and replenishment process."""
        while True:
            if self.replenishment is not None:
                self.replenish()

                self.dispatch_or_park()
                continue

            if self.mission is None:
                self.passivate(mode="Idle at platform parking")
                continue

            request = self.mission

            self.drive_route(request.outbound_route, "outbound", request=request)

            request.arrived_min = float(self.env.now())
            request.status = "awaiting_service"

            self._set_state("onsite_wait")

            request.arrived.set(True)

            self.wait((request.released, True), mode="Assigned to aircraft at stand")

            self.finish_service_return(request)
            self.dispatch_or_park()

    def swap_at_depot(self, event):
        """Release the tractor while its previous trailer refills separately."""
        # Detach the trailer before waiting for a replacement.
        self.detach_trailer()
        request = self.fleet.next_request(self) or self.fleet.next_request(self, require_gate=False)
        required = request.quantity if request else 0.0
        while True:
            trailer = self.fleet.reserve_trailer(self, required)
            if trailer is not None:
                break
            self._set_state("trailer_wait")
            changed = self.fleet.trailer_stock_changed[self.energy_type]
            self.wait((changed, changed.value() + 1), mode="Waiting for compatible filled trailer")
        depot = self.fleet.depots[self.energy_type]
        self._set_state("depot_queue")
        self.request(depot, mode="Waiting for trailer swap bay")
        try:
            event.update(start_min=float(self.env.now()), status="swapping",
                         new_trailer_id=trailer.trailer_id)
            if self.return_request is not None:
                self.return_request.replenishment_start_min = event["start_min"]
            self._set_state("trailer_swap")
            self.hold(self.settings.trailers.swap_time_min, mode="Detach/attach replacement trailer")
            self.attach_trailer(trailer)
            event.update(end_min=float(self.env.now()), status="complete",
                         replacement_stock_kg=trailer.remaining_quantity)
        finally:
            self.release(depot)

    def drive_route(
        self,
        route,
        movement,
        request=None,
        replenishment_id=None,
    ):
        """Recheck closures at every junction and wait when no safe route exists."""
        airport = self.env.airport
        destination = route.nodes[-1]
        travel_state = self.state_name
        if not hasattr(airport, "service_road_movements"):
            airport.service_road_movements = {}
        event = dict(
            truck_id=self.truck_id,
            request_id=(request.request_id if request else None),
            replenishment_id=replenishment_id,
            aircraft_key=(request.aircraft.result_key if request else None),
            energy_type=self.energy_type.value,
            movement=movement,
            path=" -> ".join(route.nodes),
            distance_m=route.distance_m,
            planned_duration_min=(route.duration_min),
            start_min=float(self.env.now()),
            end_min=None,
            actual_path=self.location,
            actual_distance_m=0.0,
            safety_wait_observed_min=0.0,
            _safety_wait_intervals=[],
            _road_segments=[],
        )

        self.fleet.route_events.append(event)

        actual_nodes = [self.location]
        progress = dict(truck=self, remaining_nodes=route.nodes, moving=False)
        airport.service_road_movements[self.truck_id] = progress
        try:
            # Recalculate the remaining road route at each junction.
            while self.location != destination:
                try:
                    permitted = airport.truck_route(
                        self.location, destination, truck_id=self.truck_id)
                except ServiceRoadUnavailableError:
                    if self.state_name != "safety_wait":
                        self._set_state("safety_wait", self.location, destination)
                        interval = dict(start_min=float(self.env.now()), end_min=None)
                        event["_safety_wait_intervals"].append(interval)
                    self.hold(getattr(self.env, "constraint_poll_interval", 0.1),
                              mode="Waiting for hydrogen service-road closure")
                    continue
                if self.state_name == "safety_wait":
                    interval["end_min"] = float(self.env.now())
                    event["safety_wait_observed_min"] += interval["end_min"] - interval["start_min"]
                    self._set_state(travel_state, self.location, destination)
                origin, next_node = permitted.nodes[:2]
                edge = airport.service_network.edges[origin, next_node]
                progress.update(remaining_nodes=permitted.nodes, moving=True)
                segment = dict(from_node=origin, to_node=next_node,
                               start_min=float(self.env.now()), end_min=None)
                event["_road_segments"].append(segment)
                self.hold(edge["travel_time_min"],
                          mode=f"Truck {movement}: {origin} -> {next_node}")
                segment["end_min"] = float(self.env.now())
                progress["moving"] = False
                self.location = next_node
                actual_nodes.append(next_node)
                event["actual_path"] = " -> ".join(actual_nodes)
                event["actual_distance_m"] += edge["length_m"]
            event["end_min"] = float(self.env.now())
        finally:
            airport.service_road_movements.pop(self.truck_id, None)


class FuelTruckFleet:
    """Queue service requests by carrier and dispatch compatible trucks with sufficient stock."""

    def __init__(self, environment, settings, platform_parking_id="PLATFORM_PARKING"):
        """Initialize the truck fleet, depots, queues and service-road routes."""
        self.env = environment
        self.settings = settings
        self.platform_parking_id = platform_parking_id
        parking = environment.airport.service_locations.get(platform_parking_id)
        if parking is None or parking["node_type"] != "parking":
            raise ValueError(f"Platform parking {platform_parking_id!r} must be a parking node in service_nodes")

        self.requests = []
        self.route_events = []
        self.replenishments = []
        self.inventory_events = []

        self.routes = {}

        self.pending = {kind: deque() for kind in EnergyServiceType}

        self.depots = {}
        self.trucks = []
        self.trailers = []
        self.trailer_refills = []
        self.trailer_stock_changed = {}
        self.trailer_refill_bays = {}

        for kind, spec in settings.items():
            location = environment.airport.service_locations.get(spec.depot_id)

            carriers = set(input_text(location.get("energy_type", "")).lower().split(";")) if location else set()
            if (
                location is None
                or location["node_type"] != "depot"
                or not ({kind.value, "all"} & carriers)
            ):
                raise ValueError(f"Invalid {kind.value} depot {spec.depot_id} in Excel")

            for gate in environment.gates:
                if gate.assignable:
                    self.route(
                        spec.depot_id,
                        gate.service_node,
                    )
                    self.route(
                        gate.service_node,
                        spec.depot_id,
                    )
                    self.route(platform_parking_id, gate.service_node)
                    self.route(gate.service_node, platform_parking_id)
            self.route(platform_parking_id, spec.depot_id)
            self.route(spec.depot_id, platform_parking_id)

            self.depots[kind] = sim.Resource(
                f"{kind.value} depot replenishment",
                capacity=spec.depot_capacity,
                env=environment,
            )

            if spec.trailers is not None:
                self.trailer_stock_changed[kind] = sim.State(
                    f"{kind.value} ready trailer changes", value=0, monitor=False, env=environment)
                self.trailer_refill_bays[kind] = sim.Resource(
                    f"{kind.value} trailer refill/supply slots",
                    capacity=spec.trailers.refill_capacity, env=environment)
                for index in range(1, spec.trailers.count + 1):
                    trailer_id = f"{kind.value.upper()}_TRAILER_{index:02}"
                    self.trailers.append(FuelTrailer(name=trailer_id, trailer_id=trailer_id,
                        energy_type=kind, fleet=self, settings=spec, env=environment))

            for index in range(1, spec.count + 1):
                truck_id = f"{kind.value.upper()}_{index:02}"

                vehicle = replace(
                    spec,
                    vehicle_overrides={},
                    **spec.vehicle_overrides.get(
                        truck_id,
                        {},
                    ),
                )
                if spec.trailers is not None:
                    vehicle = replace(vehicle, initial_quantity=0.0)

                self.trucks.append(
                    FuelTruck(
                        name=truck_id,
                        truck_id=truck_id,
                        energy_type=kind,
                        fleet=self,
                        settings=vehicle,
                        env=environment,
                    )
                )

        for truck in self.trucks:
            if truck.settings.trailers is not None:
                trailer = self.reserve_trailer(truck, 0.0)
                if trailer is not None:
                    truck.attach_trailer(trailer)

    def notify_trailers(self, kind):
        changed = self.trailer_stock_changed[kind]
        changed.set(changed.value() + 1)

    def reserve_trailer(self, truck, required):
        """Reserve one compatible ready trailer atomically in the event loop."""
        candidates = [t for t in self.trailers if t.energy_type is truck.energy_type
                      and t.state == "available" and t.truck is None
                      and t.remaining_quantity + 1e-8 >= required]
        if not candidates:
            return None
        trailer = min(candidates, key=lambda t: t.trailer_id)
        trailer.truck = truck
        trailer._set_state("reserved_for_swap")
        return trailer

    def route(self, origin, destination):
        """Cache nominal service routes for dispatch estimates."""
        key = (origin, destination)

        if key not in self.routes:
            self.routes[key] = self.env.airport.truck_route(
                origin, destination, ignore_active_safety=True
            )

        return self.routes[key]

    @classmethod
    def from_config(cls, environment, configuration):
        """Create a truck fleet from the simulation configuration."""
        if not isinstance(configuration, dict):
            raise ValueError("Provide on_stand_trucks with vehicle inventories and rates")

        if configuration.get("enabled", True) is not True:
            raise ValueError(
                "Inventory-based servicing requires the truck fleet; remove enabled=false"
            )

        if configuration.get("dispatch_policy", "fifo") != "fifo":
            raise ValueError("The implemented truck dispatch_policy is 'fifo'")

        fleets = configuration.get("fleets")

        if not isinstance(fleets, dict) or set(fleets) != {
            kind.value for kind in EnergyServiceType
        }:
            raise ValueError("Provide saf, hydrogen and electric fleet settings; count may be zero")

        parsed = {
            kind: parse_truck_fleet_settings(
                kind.value,
                fleets[kind.value],
            )
            for kind in EnergyServiceType
        }

        parsed = {kind: spec for kind, spec in parsed.items()
                  if service_scenario(environment, kind.value) == "on-stand"}

        fleet = cls(
            environment,
            parsed,
            platform_parking_id=input_text(configuration.get("platform_parking_id", "PLATFORM_PARKING")),
        )
        fleet.assignment_timing = configuration.get("assignment_timing", "arrival")
        fleet.selection_rule = configuration.get("selection_rule", "planned")
        if fleet.assignment_timing not in ("arrival", "request"):
            raise ValueError("assignment_timing must be arrival or request")
        if fleet.selection_rule not in ("planned", "workload"):
            raise ValueError("selection_rule must be planned or workload")
        return fleet

    def validate_demand(self, demand, scenario, label="Aircraft"):
        """Check that each energy demand can be served by a compatible truck."""
        for kind, key in (
            (EnergyServiceType.SAF, "saf_required_kg"),
            (EnergyServiceType.HYDROGEN, "hydrogen_required_kg"),
            (EnergyServiceType.ELECTRIC, "electric_required_kwh"),
        ):
            quantity = demand[key]

            if quantity == 0 or (service_scenario(self.env, kind.value) == "remote"):
                continue

            trucks = [truck for truck in self.trucks if truck.energy_type is kind]

            if not trucks:
                raise ValueError(
                    f"{label}: positive {kind.value} demand but no compatible vehicles"
                )

            if (
                kind is not EnergyServiceType.HYDROGEN
                and quantity > max(truck.settings.capacity for truck in trucks) + 1e-8
            ):
                raise ValueError(
                    f"{label}: {quantity} exceeds every {kind.value} truck's full capacity."
                )

    def delivery_quantity(self, kind, remaining):
        """Limit a hydrogen delivery to one trailer. Other services request the full quantity."""
        if kind is not EnergyServiceType.HYDROGEN:
            return remaining
        capacities = [truck.settings.capacity for truck in self.trucks if truck.energy_type is kind]
        if not capacities:
            raise ValueError(f"No compatible {kind.value} vehicles")
        return min(remaining, max(capacities))

    def preassign(self, aircraft, requested_kind=None, quantity=None):
        """Assign a truck at landing from the gate plan or fallback ranking."""
        if not hasattr(aircraft, "preassigned_truck_requests"):
            aircraft.preassigned_truck_requests = {}
        for kind in EnergyServiceType:
            if requested_kind is not None and kind is not requested_kind:
                continue
            previous = aircraft.preassigned_truck_requests.get(kind)
            if previous is not None and (previous.released_min is None
                    or kind is not EnergyServiceType.HYDROGEN or quantity is None):
                continue
            requested = (quantity if quantity is not None
                         else aircraft.energy_requirements[kind.value])
            mobile = service_scenario(self.env, kind.value) == "on-stand"
            if not mobile or requested <= 0:
                continue
            delivery = self.delivery_quantity(kind, requested)
            candidates = [
                truck
                for truck in self.trucks
                if truck.energy_type is kind and truck.settings.capacity + 1e-8 >= delivery
            ]
            if not candidates:
                raise ValueError(
                    f"No {kind.value} truck can carry the uplift for {aircraft.info.id}"
                )

            def workload(truck):
                unfinished = sum(
                    r.preassigned_truck is truck and r.released_min is None for r in self.requests
                )
                return (
                    unfinished,
                    not truck.available,
                    truck.remaining_quantity + 1e-8 < delivery,
                    truck.truck_id,
                )

            planner = getattr(self.env, "gate_planner", None)
            # Dispatch follow-up deliveries independently of the arrival booking.
            use_plan = (previous is None and planner is not None
                        and getattr(self, "selection_rule", "planned") == "planned")
            planned_id = planner.planned_truck_id(aircraft, kind) if use_plan else None
            truck = next((item for item in candidates if item.truck_id == planned_id), None)
            assignment_source = "rolling_horizon_plan" if truck is not None else "workload_fallback"
            if truck is None:
                truck = min(candidates, key=workload)
            if previous is not None:
                assignment_source = "continuation_workload"
            key = len(self.requests) + 1
            states = [
                sim.State(f"truck_request_{key}_{label}", value=False, monitor=False, env=self.env)
                for label in ("assigned", "arrived", "released")
            ]
            request = TruckServiceRequest(
                key,
                aircraft,
                kind,
                "",
                float(self.env.now()),
                *states,
                quantity=delivery,
                preassigned_truck=truck,
                preassigned_min=float(self.env.now()),
                status="preassigned",
            )
            request.assignment_source = assignment_source
            request.planned_truck_id = planned_id
            self.requests.append(request)
            self.pending[kind].append(request)
            aircraft.preassigned_truck_requests[kind] = request

    def bind_gate(self, aircraft):
        """Give planned jobs their destination after the aircraft obtains a gate."""
        if aircraft.assigned_gate is None:
            return
        for request in getattr(aircraft, "preassigned_truck_requests", {}).values():
            request.gate_id = aircraft.assigned_gate.gate_id
        self.dispatch()

    def next_request(self, truck, require_gate=True):
        """Oldest compatible job already assigned to this specific truck."""
        return next((r for r in self.pending[truck.energy_type]
                     if r.preassigned_truck is truck and (r.gate_id or not require_gate)), None)

    def dispatch(self, current_truck=None):
        """Dispatch each truck's oldest job whose aircraft has obtained a gate."""
        for truck in self.trucks:
            if not truck.available:
                continue
            queue = self.pending[truck.energy_type]
            request = self.next_request(truck)
            if request is None:
                continue
            if truck.remaining_quantity + 1e-8 >= request.quantity:
                queue.remove(request)
                truck.assign(request)
            else:
                truck.schedule_replenishment(
                    "insufficient_for_preassigned_request", request.request_id
                )
            if truck is not current_truck:
                truck.activate()

    def serve(self, aircraft, energy_type, quantity, transfer, operation):
        """Request a truck and perform the aircraft energy service."""
        kind = EnergyServiceType(energy_type)

        demand = dict(saf_required_kg=0.0, hydrogen_required_kg=0.0, electric_required_kwh=0.0)

        demand[
            {
                EnergyServiceType.SAF: "saf_required_kg",
                EnergyServiceType.HYDROGEN: "hydrogen_required_kg",
                EnergyServiceType.ELECTRIC: "electric_required_kwh",
            }[kind]
        ] = quantity

        self.validate_demand(demand, "on-stand", f"Aircraft {aircraft.info.id}")

        if getattr(aircraft, "_truck_service_request", None) is not None:
            raise RuntimeError("Aircraft already has an active truck request")

        self.preassign(aircraft, requested_kind=kind, quantity=quantity)
        request = aircraft.preassigned_truck_requests.get(kind)
        if request is None or not math.isclose(request.quantity, quantity, abs_tol=1e-8):
            raise ValueError("Energy service does not match its truck booking")
        if request.service_requested_min is not None:
            raise RuntimeError("This preassigned truck service has already been requested")
        request.service_requested_min = float(self.env.now())
        request.transfer = transfer
        self.bind_gate(aircraft)

        with self.env.results.interval(
            aircraft, "truck_queue_wait", f"Waiting for {kind.value} truck", context=request.context
        ):
            aircraft.wait((request.assigned, True), mode=f"Waiting for {kind.value} truck")

        with self.env.results.interval(
            aircraft,
            "truck_travel_wait",
            f"Waiting for {kind.value} truck arrival",
            context=request.context,
        ):
            aircraft.wait((request.arrived, True), mode=f"Waiting for {kind.value} truck arrival")

        aircraft._truck_service_request = request

        try:
            aircraft.run_energy_operation(
                transfer, request.delivery_rate_per_min, request.truck.truck_id, "truck", operation
            )

            request.service_completed = True

        finally:
            aircraft._truck_service_request = None

            request.released_min = float(self.env.now())

            request.released.set(True)

    def export(self, directory, horizon):
        """Export truck operations and fleet summary results."""

        def duration(start, end):
            # Clip unfinished vehicle events to the observation window.
            return (
                0.0
                if start is None
                else max(0.0, min(horizon, end if end is not None else horizon) - start)
            )

        truck_rows = []
        mission_rows = []
        windows = operating_windows(getattr(self.env, "start_time", None), horizon)

        for truck in self.trucks:
            totals = dict.fromkeys(TRUCK_STATES, 0.0)

            for event in truck.state_events:
                observed = duration(event["start_min"], event["end_min"])

                totals[event["state"]] += observed

            own = [request for request in self.requests if request.truck is truck]

            delivered = 0.0
            replenished = 0.0
            attached_stock = 0.0
            returned_stock = 0.0

            for event in truck.inventory_events:
                amount = inventory_amount(event, horizon)

                if event["direction"] == "delivery":
                    delivered += amount
                elif event["direction"] == "replenishment":
                    replenished += amount
                elif event["direction"] == "trailer_attachment":
                    attached_stock += amount
                elif event["direction"] == "trailer_detachment":
                    returned_stock += amount

            ending = truck.quantity_at(horizon)

            truck_rows.append(
                dict(
                    truck_id=truck.truck_id,
                    energy_type=truck.energy_type.value,
                    depot_id=truck.settings.depot_id,
                    platform_parking_id=self.platform_parking_id,
                    replenish_below_fraction=truck.settings.replenish_below_fraction,
                    state_at_end=truck.state_name,
                    location_at_end=truck.location,
                    dispatched_missions=len(own),
                    completed_services=sum(request.service_completed for request in own),
                    completed_cycles=sum(request.cycle_end_min is not None for request in own),
                    quantity_unit=truck.unit,
                    capacity=truck.settings.capacity,
                    initial_quantity=(truck.settings.initial_quantity),
                    remaining_quantity=ending,
                    delivery_rate_per_min=(truck.settings.delivery_rate_per_min),
                    depot_rate_per_min=(truck.settings.depot_rate_per_min),
                    delivered_observed_quantity=delivered,
                    replenished_observed_quantity=replenished,
                    trailer_id_at_end=truck.trailer.trailer_id if truck.trailer else None,
                    trailer_stock_received_kg=attached_stock,
                    trailer_stock_returned_kg=returned_stock,
                    inventory_balance_error=(
                        truck.settings.initial_quantity
                        + replenished
                        + attached_stock
                        - returned_stock
                        - delivered
                        - ending
                    ),
                    replenishments_started=sum(
                        replenishment["truck_id"] == truck.truck_id
                        for replenishment in self.replenishments
                    ),
                    **{f"{state}_observed_min": value for state, value in totals.items()},
                    **truck_operating_metrics(truck.state_events, windows),
                    unavailable_pct=(
                        100 * (horizon - totals["idle"]) / horizon if horizon else 0.0
                    ),
                    service_utilization_pct=(
                        100 * totals["servicing"] / horizon if horizon else 0.0
                    ),
                )
            )

        for req in self.requests:
            mission_rows.append(
                dict(
                    request_id=req.request_id,
                    aircraft_key=req.aircraft.result_key,
                    aircraft_id=str(req.aircraft.info.id),
                    energy_type=req.energy_type.value,
                    gate_id=req.gate_id,
                    truck_id=(req.truck.truck_id if req.truck else None),
                    trailer_id=req.trailer_id,
                    status=req.status,
                    requested_min=req.requested_min,
                    preassigned_min=req.preassigned_min,
                    assignment_source=getattr(req, "assignment_source", "workload_fallback"),
                    planned_truck_id=getattr(req, "planned_truck_id", None),
                    preassigned_truck_id=(
                        req.preassigned_truck.truck_id if req.preassigned_truck else None
                    ),
                    service_requested_min=req.service_requested_min,
                    dispatched_min=req.dispatched_min,
                    arrived_min=req.arrived_min,
                    service_start_min=req.service_start_min,
                    service_end_min=req.service_end_min,
                    released_min=req.released_min,
                    return_destination=req.return_destination,
                    return_reason=req.return_reason,
                    return_start_min=req.return_start_min,
                    return_arrival_min=req.return_arrival_min,
                    return_travel_observed_min=duration(
                        req.return_start_min, req.return_arrival_min
                    ),
                    depot_arrival_min=req.depot_arrival_min,
                    replenishment_start_min=req.replenishment_start_min,
                    cycle_end_min=req.cycle_end_min,
                    service_completed=req.service_completed,
                    cycle_completed=(req.cycle_end_min is not None),
                    requested_quantity=req.quantity,
                    quantity_unit=(
                        "kWh" if req.energy_type is EnergyServiceType.ELECTRIC else "kg"
                    ),
                    effective_rate_per_min=(
                        (req.transfer or {}).get(
                            "effective_rate_per_min", req.delivery_rate_per_min
                        )
                    ),
                    planned_transfer_min=((req.transfer or {}).get("planned_transfer_min")),
                    delivered_observed_quantity=(
                        observed_transfer(
                            req.quantity,
                            req.delivery_rate_per_min,
                            req.service_start_min,
                            req.service_end_min,
                            horizon,
                            profile=(req.transfer or {}).get("_charging_profile"),
                        )
                    ),
                    preassignment_to_dispatch_observed_min=duration(
                        req.preassigned_min, req.dispatched_min
                    ),
                    travel_observed_min=duration(req.dispatched_min, req.arrived_min),
                    queue_wait_observed_min=duration(req.service_requested_min, req.dispatched_min),
                    travel_wait_observed_min=duration(
                        (
                            max(req.service_requested_min, req.dispatched_min)
                            if req.service_requested_min is not None
                            and req.dispatched_min is not None
                            else None
                        ),
                        req.arrived_min,
                    ),
                    service_observed_min=duration(req.service_start_min, req.service_end_min),
                )
            )

        refills = [
            dict(
                replenishment,
                observed_quantity=observed_transfer(
                    replenishment["quantity"],
                    replenishment["rate_per_min"],
                    replenishment["start_min"],
                    replenishment["end_min"],
                    horizon,
                ),
                travel_observed_min=duration(
                    replenishment["requested_min"], replenishment["depot_arrival_min"]
                ),
                queue_observed_min=duration(
                    replenishment["depot_arrival_min"], replenishment["start_min"]
                ),
                replenishing_observed_min=duration(
                    replenishment["start_min"], replenishment["end_min"]
                ),
                completed=(replenishment["end_min"] is not None),
            )
            for replenishment in self.replenishments
        ]

        route_rows = [
            dict(
                route,
                safety_wait_observed_min=sum(
                    max(
                        0.0,
                        min(
                            horizon,
                            interval["end_min"] if interval["end_min"] is not None else horizon,
                        )
                        - interval["start_min"],
                    )
                    for interval in route["_safety_wait_intervals"]
                ),
                safety_wait_intervals=packed(
                    [
                        dict(
                            start_min=interval["start_min"],
                            end_min=min(
                                horizon,
                                interval["end_min"] if interval["end_min"] is not None else horizon,
                            ),
                        )
                        for interval in route["_safety_wait_intervals"]
                    ]
                ),
                road_segments=packed(
                    [
                        dict(
                            segment,
                            observed_end_min=min(
                                horizon,
                                segment["end_min"] if segment["end_min"] is not None else horizon,
                            ),
                        )
                        for segment in route["_road_segments"]
                    ]
                ),
                observed_duration_min=duration(route["start_min"], route["end_min"]),
            )
            for route in self.route_events
        ]

        write_csv(
            directory / "truck_route_events.csv",
            route_rows,
            [
                "truck_id",
                "request_id",
                "replenishment_id",
                "aircraft_key",
                "energy_type",
                "movement",
                "path",
                "distance_m",
                "planned_duration_min",
                "start_min",
                "end_min",
                "observed_duration_min",
                "actual_path",
                "actual_distance_m",
                "safety_wait_observed_min",
                "safety_wait_intervals",
                "road_segments",
            ],
        )

        write_csv(directory / "truck_missions.csv", mission_rows, MISSION_FIELDS)

        write_csv(directory / "truck_results.csv", truck_rows, TRUCK_FIELDS)

        write_csv(directory / "truck_replenishments.csv", refills, REPLENISHMENT_FIELDS)

        return dict(
            **self.export_trailers(directory, horizon),
            truck_requests=len(self.requests),
            truck_count=len(self.trucks),
            truck_services_completed=sum(request.service_completed for request in self.requests),
            truck_requests_unfinished=sum(
                not request.service_completed for request in self.requests
            ),
            truck_cycles_unfinished=sum(
                request.truck is not None and request.cycle_end_min is None
                for request in self.requests
            ),
            truck_replenishments=len(refills),
            truck_replenishments_unfinished=sum(not refill["completed"] for refill in refills),
            truck_safety_wait_observed_min=sum(
                row["safety_wait_observed_min"] for row in route_rows
            ),
            truck_inventory_balance_error_max=max(
                (abs(row["inventory_balance_error"]) for row in truck_rows), default=0.0
            ),
        )


    def export_trailers(self, directory, horizon):
        """Report physical fuel once, on its trailer, including unfinished refills."""
        rows, refills = [], []
        for trailer in self.trailers:
            delivered = sum(inventory_amount(e, horizon) for e in trailer.inventory_events if e["direction"] == "delivery")
            replenished = sum(inventory_amount(e, horizon) for e in trailer.inventory_events if e["direction"] == "replenishment")
            remaining = trailer.quantity_at(horizon)
            rows.append(dict(trailer_id=trailer.trailer_id, energy_type=trailer.energy_type.value,
                capacity_kg=trailer.capacity, initial_quantity_kg=trailer.capacity,
                remaining_quantity_kg=remaining, delivered_observed_kg=delivered,
                replenished_observed_kg=replenished, state_at_end=trailer.state,
                attached_truck_id=trailer.truck.truck_id if trailer.truck else None,
                inventory_balance_error=trailer.capacity + replenished - delivered - remaining))
        for job in self.trailer_refills:
            trailer = next(t for t in self.trailers if t.trailer_id == job["trailer_id"])
            event = next((e for e in trailer.inventory_events if e["direction"] == "replenishment" and e["start_min"] == job["start_min"]), None)
            refills.append(dict(job, observed_quantity_kg=inventory_amount(event,horizon) if event else 0.0,
                queue_observed_min=max(0.0,min(horizon,job["start_min"] if job["start_min"] is not None else horizon)-job["requested_min"]),
                completed=job["end_min"] is not None and job["end_min"] <= horizon))
        write_csv(directory/"trailer_results.csv", rows, ["trailer_id","energy_type","capacity_kg","initial_quantity_kg","remaining_quantity_kg","delivered_observed_kg","replenished_observed_kg","state_at_end","attached_truck_id","inventory_balance_error"])
        write_csv(directory/"trailer_refills.csv", refills, ["refill_id","trailer_id","energy_type","depot_id","requested_min","start_min","end_min","quantity_kg","planned_duration_min","status","observed_quantity_kg","queue_observed_min","completed"])
        waits=sum(max(0.0,min(horizon,e["end_min"] if e["end_min"] is not None else horizon)-e["start_min"]) for truck in self.trucks for e in truck.state_events if e["state"] == "trailer_wait")
        return dict(trailer_count=len(rows), trailer_refills_started=len(refills),
            trailer_refills_completed=sum(r["completed"] for r in refills),
            trailer_swaps_started=sum(e.get("replenishment_mode") == "trailer_swap" for e in self.replenishments),
            trailer_wait_observed_min=waits,
            trailer_inventory_balance_error_max=max((abs(r["inventory_balance_error"]) for r in rows),default=0.0))


MISSION_FIELDS = [
    "request_id",
    "aircraft_key",
    "aircraft_id",
    "energy_type",
    "gate_id",
    "truck_id",
    "status",
    "requested_min",
    "preassigned_min",
    "preassigned_truck_id",
    "assignment_source",
    "planned_truck_id",
    "service_requested_min",
    "preassignment_to_dispatch_observed_min",
    "travel_observed_min",
    "dispatched_min",
    "arrived_min",
    "service_start_min",
    "service_end_min",
    "released_min",
    "return_destination",
    "return_reason",
    "return_start_min",
    "return_arrival_min",
    "return_travel_observed_min",
    "depot_arrival_min",
    "replenishment_start_min",
    "cycle_end_min",
    "service_completed",
    "cycle_completed",
    "requested_quantity",
    "quantity_unit",
    "effective_rate_per_min",
    "planned_transfer_min",
    "delivered_observed_quantity",
    "queue_wait_observed_min",
    "travel_wait_observed_min",
    "service_observed_min",
]


TRUCK_FIELDS = [
    "truck_id",
    "energy_type",
    "depot_id",
    "platform_parking_id",
    "replenish_below_fraction",
    "state_at_end",
    "location_at_end",
    "dispatched_missions",
    "completed_services",
    "completed_cycles",
    "quantity_unit",
    "capacity",
    "initial_quantity",
    "remaining_quantity",
    "delivery_rate_per_min",
    "depot_rate_per_min",
    "delivered_observed_quantity",
    "replenished_observed_quantity",
    "inventory_balance_error",
    "replenishments_started",
]


TRUCK_FIELDS += [state + "_observed_min" for state in TRUCK_STATES]


TRUCK_FIELDS += [
    "unavailable_pct",
    "service_utilization_pct",
    "operating_window_observed_min",
    "operating_window_idle_min",
    "operating_window_busy_min",
    "operating_window_utilization_pct",
]


REPLENISHMENT_FIELDS = [
    "replenishment_id",
    "truck_id",
    "energy_type",
    "quantity_unit",
    "depot_id",
    "reason",
    "trigger_request_id",
    "requested_min",
    "depot_arrival_min",
    "start_min",
    "end_min",
    "quantity",
    "rate_per_min",
    "status",
    "observed_quantity",
    "travel_observed_min",
    "queue_observed_min",
    "replenishing_observed_min",
    "completed",
]


MISSION_FIELDS += ["trailer_id"]


TRUCK_FIELDS += ["trailer_id_at_end", "trailer_stock_received_kg", "trailer_stock_returned_kg"]


REPLENISHMENT_FIELDS += ["replenishment_mode", "old_trailer_id", "new_trailer_id", "replacement_stock_kg"]
