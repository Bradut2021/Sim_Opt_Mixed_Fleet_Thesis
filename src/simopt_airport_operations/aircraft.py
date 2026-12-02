"""Aircraft and the process that creates them from the flight schedule."""

from __future__ import annotations

import math
import time
from typing import Any, TYPE_CHECKING

import salabim as sim

from .service_policy import service_scenario
from .durations import handling_profile_code, sample_turnaround_durations
from simopt_airport_operations.data_classes import (
    ELYSIAN_E9X,
    AircraftInfo,
    ElectricChargingProfile,
    EnergyServiceType,
)
from simopt_airport_operations.results import keyed_rng
from simopt_airport_operations.utils import finite_quantity
from .movement import SafetyCycle, TaxiLeg

if TYPE_CHECKING:
    from .gates import Gate


class Aircraft(sim.Component):
    """Run one aircraft's arrival, turnaround and departure."""

    # pylint: disable=arguments-differ
    def setup(
        self,
        info: AircraftInfo,
        state_of_charge: float | None,
        schedule_index: int | None = None,
    ) -> None:
        """Initialise aircraft state and derive its handling and service requirements."""
        self.info = info
        self.schedule_index = schedule_index
        self.planned_gate_id = None
        self.gate_assignment_reason = None
        self.gate_selection_checks = 0
        self.aircraft_id = info.id
        self.aircraft_type = info.type
        self.aircraft_code = info.code
        # Use the handling code for task durations and the dimensional code for stand access.
        self.handling_profile_code = handling_profile_code(
            self.env.turnaround_config, info.code, info.model
        )
        self.eta = info.eta
        self.etd = info.etd
        self.state_of_charge = state_of_charge
        self.initial_state_of_charge = state_of_charge
        self.physical_state_of_charge = state_of_charge

        self.ata: float = self.env.now()
        self.atd: float | None = None
        self.assigned_gate: Gate | None = None

        self.taxi_in_distance_m: float = 0.0
        self.taxi_in_path: tuple[str, ...] = ()

        self.taxi_out_distance_m: float = 0.0
        self.taxi_out_path: tuple[str, ...] = ()

        self.gate_wait_start_time: float | None = None
        self.gate_wait_end_time: float | None = None
        self.gate_arrival_time: float | None = None

        self.service_start_time: float | None = None
        self.service_finish_time: float | None = None
        self.task_timings: dict[str, dict[str, float | None]] = {}
        self.constraint_wait_times: dict[str, float] = {}

        self.departure_time: float = float("inf")
        self.gate_assignment_time: float | None = None
        self.gate_departure_time: float | None = None
        self.env.results.register(self)
        self._energy_transfer = None
        self._recording_branch = "main"
        self.parallel_turnaround = None
        self.turnaround_mode = "hydrogen_sequential" if info.type == "Hydrogen" else "parallel"
        self.energy_requirements = {
            "saf": finite_quantity(info.saf_required_kg, "saf_required_kg"),
            "hydrogen": finite_quantity(info.hydrogen_required_kg, "hydrogen_required_kg"),
            "electric": finite_quantity(info.electric_required_kwh, "electric_required_kwh"),
        }
        self.service_durations = sample_turnaround_durations(
            self.env.turnaround_config,
            self.env.airport.hydrogen_safety["phase_durations_min"],
            info.type,
            self.handling_profile_code,
            lambda key: keyed_rng(self.env.seed, info.id, info.eta, key),
        )
        planner = getattr(self.env, "gate_planner", None)
        if planner is not None:
            planner.register(self)

    def process(self) -> None:
        """Run gate admission, taxi-in, turnaround and taxi-out in order."""
        if getattr(self.env.fuel_truck_fleet, "assignment_timing", "arrival") == "arrival":
            self.env.fuel_truck_fleet.preassign(self)

        self.gate_assignment_module()
        if self.assigned_gate is None:
            raise ValueError(
                f"Aircraft_{self.info.id} not assigned to a gate, but process continued."
            )
        self.env.fuel_truck_fleet.bind_gate(self)

        self.taxiing_in_module()
        self.record_gate_arrival(self.assigned_gate)
        self.assigned_gate.perform_turnaround(self)
        self.taxiing_out_module()
        self.atd = self.get_departure_time()
        self.departure_time = self.atd

        if self.departure_time == float("inf"):
            raise ValueError(f"Warning aircraft departure time set to: {self.departure_time}")


    def gate_assignment_module(self) -> None:
        """Request a gate and wait for admission."""
        with self.env.results.interval(self, "gate_wait", "Waiting for a gate"):
            planner = getattr(self.env, "gate_planner", None)
            if planner is not None and planner.enabled:
                while self.assigned_gate is None:
                    selected = self.env.airport.request_gate(self)
                    if selected is not None:
                        self.passivate()
                        break
                    self.hold(planner.settings["recheck_interval_min"],
                              mode="Waiting for a currently feasible planned gate")
                return
            self.env.airport.request_gate(self)
            self.passivate()

    def taxiing_in_module(self):
        self.move_aircraft(
            self.env.airport.arrival_runway_configuration,
            self.assigned_gate.network_node,
            "taxi-in",
        )

    def record_gate_arrival(self, gate: Gate) -> None:
        """Record physical arrival at the assigned gate after taxi-in."""
        now = self.env.now()
        self.assigned_gate = gate
        self.gate_arrival_time = now
        gate.mark_aircraft_arrived()

    def perform_timed_activity(self, task: str, duration: float) -> float:
        """Time one activity and record any energy transfer."""
        start_time = self.env.now()
        truck_request = getattr(self, "_truck_service_request", None)
        # Count only the transfer phase toward delivered energy.
        energy = self._energy_transfer
        energy_transfer = energy is not None and task == energy["transfer_label"]

        if energy_transfer:
            if energy["transfer_start_min"] is not None:
                raise RuntimeError("Duplicate transfer within one energy service")

            if not math.isclose(duration, energy["planned_transfer_min"], rel_tol=1e-10, abs_tol=1e-10):
                raise RuntimeError("Energy duration must match the calculated transfer profile")
            energy["transfer_start_min"] = float(start_time)

            if truck_request is not None:
                truck_request.truck.begin_transfer(truck_request, task)

        context = (truck_request.context if truck_request
                   else {"gate_id": (getattr(self, "_service_gate", None) or self.assigned_gate).gate_id})
        if energy is not None:
            context = dict(context, energy_service_id=energy["energy_service_id"])

        with self.env.results.interval(self, "activity", task, context=context):
            self.hold(duration, mode=task)

        finish_time = self.env.now()
        if energy_transfer:
            energy["transfer_end_min"] = float(finish_time)
            profile = energy.get("_charging_profile")
            if profile is not None:
                self.state_of_charge = 100 * profile.completion_soc
                self.physical_state_of_charge = 100 * profile.physical_end_soc
            if truck_request is not None:
                truck_request.truck.end_transfer(truck_request)
        return finish_time - start_time

    def perform_energy_service(self, energy_type, quantity, gate, transfer_label, operation):
        """Dispatch mobile or fixed energy service and record the visit."""
        kind = EnergyServiceType(energy_type)
        quantity = finite_quantity(quantity, f"{kind.value} uplift")

        if quantity == 0:
            return

        if gate is None:
            raise ValueError("Energy service requires a service stand")

        previous = sum(
            r["requested_quantity"]
            for r in self.env.results.energy_services
            if r["aircraft_key"] == self.result_key and r["energy_type"] == kind.value
        )

        if previous + quantity > self.energy_requirements[kind.value] + 1e-8:
            raise ValueError("Energy requests exceed the aircraft's scheduled uplift")

        record = dict(
            energy_service_id=len(self.env.results.energy_services) + 1,
            aircraft_key=self.result_key,
            aircraft_id=str(self.info.id),
            aircraft_type=self.info.type,
            gate_id=gate.gate_id,
            energy_type=kind.value,
            quantity_unit="kWh" if kind is EnergyServiceType.ELECTRIC else "kg",
            requested_quantity=quantity,
            requested_min=float(self.env.now()),
            provider_id=None,
            provider_type=None,
            effective_rate_per_min=None,
            planned_transfer_min=None,
            transfer_label=transfer_label,
            transfer_start_min=None,
            transfer_end_min=None,
            service_end_min=None,
        )

        self.env.results.energy_services.append(record)

        mobile = service_scenario(self.env, kind.value) == "on-stand"

        if mobile:
            if self.env.fuel_truck_fleet is None:
                raise ValueError(
                    "This service needs a configured truck fleet with capacity and rate"
                )

            return self.env.fuel_truck_fleet.serve(self, kind, quantity, record, operation)

        if kind is EnergyServiceType.HYDROGEN:
            if gate is not self.env.airport.remote_h2_stand:
                raise ValueError("Fixed hydrogen service must occur at the configured remote stand")

            rate = self.env.airport.remote_h2_rate_per_min
            provider_type = "fixed_hydrogen"

        else:
            if not gate.fixed_charger:
                raise ValueError(f"Gate {gate.gate_id} has no fixed charger")

            rate = gate.fixed_charging_power_for(self.info) / 60.0
            provider_type = "fixed_charger"

        self.run_energy_operation(record, rate, gate.gate_id, provider_type, operation)

    @property
    def current_state_of_charge(self):
        """Return the current battery SoC, including an active transfer."""
        record = self._energy_transfer
        if (
            record
            and record.get("_charging_profile")
            and record.get("transfer_start_min") is not None
            and record.get("transfer_end_min") is None
        ):
            return 100 * record["_charging_profile"].soc_at(
                float(self.env.now()) - record["transfer_start_min"]
            )
        return self.state_of_charge

    @property
    def current_physical_state_of_charge(self):
        record = self._energy_transfer
        if (
            record
            and record.get("_charging_profile")
            and record.get("transfer_start_min") is not None
        ):
            return 100 * record["_charging_profile"].soc_at(
                float(self.env.now()) - record["transfer_start_min"]
            )
        return self.physical_state_of_charge

    def prepare_energy_transfer(self, record, rate, provider_id, provider_type):
        """Bind a provider and calculate transfer time before starting service."""
        rate = finite_quantity(rate, "provider delivery rate", positive=True)
        record.update(
            provider_id=provider_id,
            provider_type=provider_type,
            charging_model="constant_rate",
            effective_rate_per_min=rate,
            average_rate_per_min=rate,
            planned_transfer_min=record["requested_quantity"] / rate,
        )
        if record["energy_type"] == EnergyServiceType.ELECTRIC.value:
            settings = self.env.electric_charging_config
            profile = ElectricChargingProfile(
                capacity_kwh=self.info.battery_max_capacity,
                start_soc=self.state_of_charge / 100,
                quantity_kwh=record["requested_quantity"],
                provider_power_kw=rate * 60,
                max_c_rate=self.info.max_charge_c_rate,
                transition_soc=settings["transition_soc"],
                max_target_soc=settings["max_target_soc"],
                termination_c_rate=settings["termination_c_rate"],
            )
            record.update(profile.record_fields())
            record["_charging_profile"] = profile

    def run_energy_operation(self, record, rate, provider_id, provider_type, operation):
        """Run one energy transfer and record its start and finish."""
        if self._energy_transfer is not None:
            raise RuntimeError("An aircraft already has an active energy service")

        rate = finite_quantity(rate, "effective delivery rate", positive=True)

        self.prepare_energy_transfer(record, rate, provider_id, provider_type)

        self._energy_transfer = record

        try:
            operation(record["planned_transfer_min"])

            if record["transfer_end_min"] is None:
                raise RuntimeError("Energy routine did not finish its transfer activity")

            record["service_end_min"] = float(self.env.now())

        finally:
            self._energy_transfer = None

    def wait_for_constraint(self, duration: float, reason: str, affected_gates=None) -> None:
        """Hold for a gate constraint and add the delay to aircraft statistics."""
        with self.env.results.interval(
            self,
            "constraint_wait",
            reason,
            context=self.env.results.wait_context(self, affected_gates),
        ):
            self.hold(duration, mode=reason)

        self.constraint_wait_times[reason] = self.constraint_wait_times.get(reason, 0.0) + duration

    def perform_refueling(self, quantity: float, mode: str = "Conventional refueling"):
        """Delegate refuelling to the assigned gate."""
        if self.assigned_gate is None:
            raise ValueError(f"Aircraft {self.info.id} has no assigned gate.")

        self.perform_energy_service(
            "saf",
            quantity,
            self.assigned_gate,
            mode,
            lambda duration: self.assigned_gate.perform_refueling(self, duration, mode),
        )

    def refueling_recharging_module(self):
        """Deliver the requested uplift for each energy carrier."""
        demand = self.energy_requirements

        if self.info.type in ("Electric", "Hybrid-electric"):
            if service_scenario(self.env, "electric") == "on-stand":
                self.electric_recharging(demand["electric"])
            else:
                self.remote_electric_recharging(demand["electric"])

        if self.info.type in ("Conventional", "Hybrid-electric"):
            self.perform_refueling(demand["saf"])

        if self.info.type == "Hydrogen":
            if service_scenario(self.env, "hydrogen") == "on-stand":
                self.hydrogen_refueling(demand["hydrogen"])
            else:
                self.remote_hydrogen_refueling(demand["hydrogen"])

    def taxiing_out_module(self):
        """Taxi from the gate to the departure runway."""

        def depart():
            self.gate_departure_time = self.env.now()
            self.assigned_gate.activate()

        self.move_aircraft(
            self.assigned_gate.network_node,
            self.env.airport.departure_runway_configuration,
            "taxi-out",
            on_depart=depart,
        )

    def gate_compatibility_reasons(self, gate):
        """Return all reasons why the aircraft cannot use a given gate."""
        return self.env.airport.static_gate_reasons(self.info, gate)

    def _compatibility_reasons_from_inputs(self, gate):
        """Check gate compatibility from aircraft and gate data."""
        reasons = []
        if not gate.assignable:
            reasons.append("service_only_stand")
        if self.info.code.lower() > gate.code.lower():
            reasons.append("aircraft_size")
        if (
            self.info.type.lower() not in gate.allowed_aircraft_types
            and "all" not in gate.allowed_aircraft_types
        ):
            reasons.append("aircraft_type")
        if (service_scenario(self.env, "hydrogen") == "on-stand"
                and self.info.type == "Hydrogen"
                and gate.type not in ["Hydrogen", "Universal"]):
            reasons.append("hydrogen_infrastructure")
        if self.info.type in ["Electric", "Hybrid-electric"]:
            if service_scenario(self.env, "electric") == "on-stand":
                if gate.type not in ["Electric", "Universal"]:
                    reasons.append("electric_infrastructure")
            elif not gate.fixed_charger:
                reasons.append("fixed_charger_required")
        if getattr(self.info, "model", "") == ELYSIAN_E9X and (
            service_scenario(self.env, "electric") != "remote"
            or gate.e9x_charging_power_kw is None
        ):
            reasons.append("e9x_fixed_charger_required")
        return reasons

    def hydrogen_refueling(self, quantity, service_gate=None, task_label="Hydrogen refueling"):
        """Deliver the full uplift, using successive mobile trailers if needed."""
        gate = service_gate or self.assigned_gate
        remaining = finite_quantity(quantity, "Hydrogen uplift")
        mobile = service_scenario(self.env, "hydrogen") == "on-stand"
        while remaining > 1e-8:
            delivery = (self.env.fuel_truck_fleet.delivery_quantity(
                EnergyServiceType.HYDROGEN, remaining) if mobile else remaining)
            self.perform_energy_service(
                "hydrogen", delivery, gate, task_label,
                lambda duration: self._hydrogen_service(duration, gate, task_label),
            )
            remaining = max(0.0, remaining - delivery)

    def _hydrogen_service(self, duration, service_gate=None, task_label="Hydrogen refueling"):
        """Perform the complete hydrogen refuelling sequence including safety phases."""
        airport = self.env.airport
        gate = service_gate or self.assigned_gate
        if gate is None:
            raise ValueError("Hydrogen refuelling requires a service stand")
        if airport.hydrogen_terminal_restriction(self.info, gate):
            raise ValueError(
                f"On-stand hydrogen safety diameter exceeds terminal clearance at {gate.gate_id}"
            )

        settings = airport.hydrogen_safety
        outer = settings["outer_diameter_m"]
        transfer = settings["refueling_diameter_m"]

        # Reserve the largest footprint before opening the first phase.
        cycle = SafetyCycle(airport, self, "hydrogen", gate, max(outer, transfer))
        self._service_gate = gate

        try:
            for phase in (
                "connection",
                "initial_purging",
                "chill-down",
                "refueling",
                "final_purging",
                "disconnection",
            ):
                cycle.set_phase(phase, transfer if phase == "refueling" else outer)

                if phase == "refueling":
                    gate.wait_for_clearance(self, "Waiting for hydrogen transfer clearance")

                    gate.active_operations += 1
                    gate.active_refueling += 1

                    try:
                        self.perform_timed_activity(task_label, duration)

                    finally:
                        gate.active_operations -= 1
                        gate.active_refueling -= 1

                else:
                    self.perform_timed_activity(
                        "Hydrogen " + phase.replace("_", " "),
                        self.service_durations.get(f"hydrogen_phase_{phase}", 0.0),
                    )

        finally:
            self._service_gate = None
            cycle.release()

    def electric_recharging(self, quantity):
        """Charge the aircraft at its assigned gate in one service visit."""
        self.perform_energy_service(
            "electric", quantity, self.assigned_gate, "Electric recharging", self._electric_service
        )

    def _electric_service(self, duration):
        """Charge the aircraft at its assigned stand."""
        gate = self.assigned_gate

        if service_scenario(self.env, "electric") == "remote" and not gate.fixed_charger:
            raise ValueError(f"Gate {gate.gate_id} has no fixed charger")

        gate.perform_operation(self, duration, "Electric recharging")

    def remote_electric_recharging(self, quantity):
        """Run the charging session at the assigned fixed port."""
        self.electric_recharging(quantity)

    def remote_hydrogen_refueling(self, quantity):
        """Move the aircraft to the remote hydrogen stand, refuel, and return."""
        quantity = finite_quantity(quantity, "remote hydrogen uplift")

        if quantity == 0:
            return

        airport = self.env.airport
        home = self.assigned_gate
        remote = airport.remote_h2_stand
        station = self.env.remote_h2_station

        # Reserve the remote bay before releasing physical occupancy at the gate.
        with self.env.results.interval(
            self, "remote_capacity_wait", "Waiting for remote H2 station"
        ):
            self.request(station, mode="Waiting for remote H2 station")

        visit = dict(
            aircraft_key=self.result_key,
            home_gate=home.gate_id,
            stand_id=remote.gate_id,
            reserved_min=float(self.env.now()),
            home_departed_min=None,
            arrived_min=None,
            departed_min=None,
            released_min=None,
            home_return_min=None,
        )
        airport.remote_visits.append(visit)

        remote.current_aircraft = self
        remote.occupied = True

        def depart_home():
            home.suspend_occupancy()
            visit["home_departed_min"] = float(self.env.now())

        self.move_aircraft(
            home.network_node, remote.network_node, "remote-h2-out", on_depart=depart_home
        )

        remote.mark_aircraft_arrived()
        visit["arrived_min"] = float(self.env.now())

        self.hydrogen_refueling(
            quantity, service_gate=remote, task_label="Remote hydrogen refueling"
        )

        def depart_remote():
            remote.suspend_occupancy()
            visit["departed_min"] = float(self.env.now())

        def clear_remote(node):
            if node == airport.remote_exit_node and visit["released_min"] is None:
                visit["released_min"] = float(self.env.now())

                remote.current_aircraft = None
                remote.occupied = False

                self.release(station)

        self.move_aircraft(
            remote.network_node,
            home.network_node,
            "remote-h2-return",
            on_depart=depart_remote,
            on_node=clear_remote,
        )

        if visit["released_min"] is None:
            raise RuntimeError("Return route failed to pass the configured remote exit node")

        home.mark_aircraft_arrived()
        visit["home_return_min"] = float(self.env.now())

    def get_departure_time(self) -> Any:
        """Return the simulated departure time."""
        return self.env.now()

    def __repr__(self) -> str:
        """Return a string representation of the aircraft."""
        return f"<Aircraft(name={self.info.id})>"

    def move_aircraft(self, start_node, end_node, movement, on_depart=None, on_node=None):
        """Move the aircraft between two nodes using a taxi leg."""
        leg = TaxiLeg(
            aircraft=self,
            start_node=start_node,
            end_node=end_node,
            movement=movement,
            on_depart=on_depart,
            on_node=on_node,
            env=self.env,
        )

        self.wait((leg.done, True), mode=movement)

        return leg


class AircraftArrivals(sim.Component):
    """Create each planned flight's aircraft at its scheduled arrival time."""

    def process(self) -> None:
        """Release the planned flights one by one, in schedule order."""
        for flight in self.env.scheduled_flights:
            self.hold(flight.info.eta - self.env.now())
            aircraft = Aircraft(name=f"Aircraft_{flight.info.id}_{flight.info.type}",
                info=flight.info, state_of_charge=flight.initial_soc,
                schedule_index=flight.index, env=self.env)
            aircraft.activate()
