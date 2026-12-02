"""Gates, ground handling and the gate-planning clock."""

from __future__ import annotations

from contextlib import ExitStack

import salabim as sim

from .durations import expected_duration, handling_profile_code
from simopt_airport_operations.data_classes import ELYSIAN_E9X, AircraftInfo
from simopt_airport_operations.utils import (
    finite_quantity,
    hydrogen_ground_blocks,
    parse_aircraft_code,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .aircraft import Aircraft


class GatePlanningClock(sim.Component):
    """Replan at civil-clock boundaries, keeping live gate reservations fixed."""

    def setup(self, planner):
        self.planner = planner

    def process(self):
        while self.env.now() < self.env.sim_duration:
            self.planner.plan_window()
            _, boundary = self.planner.block_at(float(self.env.now()))
            self.hold(boundary - self.env.now(), priority=-1, mode="Next gate-planning window")


class Gate(sim.Component):
    """Manage stand admission, occupancy and turnaround."""

    # pylint: disable=arguments-differ
    def setup(
        self,
        gate_id: str,
        gate_type: str,
        gate_code: str,
        position: tuple[float, float],
        entry_node: str,
        exit_node: str,
        occupied: bool = False,
        current_aircraft: Aircraft | None = None,
    ) -> None:
        """Initialize the static and dynamic gate data."""
        self.assignable = True
        self.fixed_charger = False
        self.fixed_charging_power_kw: float | None = None
        self.e9x_charging_power_kw: float | None = None
        self.adjacent_gate_ids = set()
        self.service_node = ""
        self.physical_intervals = []
        self.parallel_handling = None

        self.gate_id = gate_id
        self.capacity: int = 1
        self.code: str = parse_aircraft_code(gate_code, f"Gate {gate_id} maximum code")
        self.allowed_aircraft_types: list[str] = ["all"]

        self.type: str = gate_type

        self.occupied = occupied
        self.is_blocked: bool = False
        self.current_aircraft = current_aircraft

        self.position: tuple[float, float] = position

        self.entry_node = entry_node
        self.exit_node = exit_node
        self.network_node = gate_id

        self.gate_waiting_queue: sim.Queue = self.env.gate_waiting_queue

        self.total_occupied_time: float = 0.0
        self._occupied_since: float | None = self.env.now() if occupied else None

        self.active_operations: int = 0

        self.h2_clearance_owner: Aircraft | None = None
        self.h2_reservation_owner: Aircraft | None = None
        self.h2_safety_phase: str | None = None

        self.active_refueling: int = 0

        self.electric_safety_owners: set[str] = set()

    def fixed_charging_power_for(self, info: AircraftInfo) -> float:
        """Return the output cap of the same charger for the selected aircraft."""
        power = (
            self.e9x_charging_power_kw if getattr(info, "model", "") == ELYSIAN_E9X
            else self.fixed_charging_power_kw
        )
        if power is None:
            raise ValueError(f"Gate {self.gate_id} has no fixed charger for aircraft {info.id}")
        return power

    def wait_for_clearance(self, aircraft, mode, actor=None):
        """Wait while a hydrogen safety zone restricts work at this stand."""
        while self.env.airport.is_gate_restricted(self, owner=aircraft):
            (actor if actor is not None else aircraft).wait_for_constraint(
                self.env.constraint_poll_interval, mode, [self]
            )
    def occupancy_rate(self, observation_end: float | None = None) -> float:
        """Return occupied time as a fraction of the observed simulation time."""
        if observation_end is None:
            observation_end = self.env.now()

        if observation_end <= 0:
            return 0.0

        occupied_time = self.total_occupied_time

        if self.occupied and self._occupied_since is not None:
            occupied_time += observation_end - self._occupied_since

        return occupied_time / observation_end

    def assign_aircraft(self, aircraft: Aircraft) -> None:
        """Reserve this gate for an aircraft before it taxis to the stand."""
        self.occupied = True
        self.current_aircraft = aircraft
        aircraft.assigned_gate = self

        if aircraft.gate_assignment_time is None:
            aircraft.gate_assignment_time = self.env.now()
            planner = getattr(self.env, "gate_planner", None)
            if planner is not None:
                planner.allocated(aircraft, self)

        if aircraft.gate_wait_start_time is not None and aircraft.gate_wait_end_time is None:
            aircraft.gate_wait_end_time = self.env.now()

    def mark_aircraft_arrived(self):
        """Mark the aircraft as physically arrived at the gate."""
        # Start physical occupancy when the aircraft reaches the stand.
        if self._occupied_since is None:
            self._occupied_since = self.env.now()

            self.physical_intervals.append(
                {
                    "aircraft_key": self.current_aircraft.result_key,
                    "start_min": float(self.env.now()),
                    "end_min": None,
                }
            )

    def release_aircraft(self):
        """Release the gate after the aircraft has completed its use of the stand."""
        released = self.current_aircraft
        self.suspend_occupancy()

        self.occupied = False
        self.current_aircraft = None

        # Recheck stands that share the released clearance buffer.
        airport = self.env.airport
        if airport.e9x_buffer_gate_id is not None and (
            self.gate_id == airport.e9x_buffer_gate_id
            or (released is not None and getattr(released.info, "model", "") == ELYSIAN_E9X)
        ):
            airport._activate_free_gates()

    def perform_operation(self, aircraft: Aircraft, duration: float, mode: str) -> None:
        """Perform a timed task once the stand is clear."""
        self.wait_for_clearance(aircraft, f"Waiting for stand clearance: {mode}")

        self.active_operations += 1

        try:
            aircraft.perform_timed_activity(mode, duration)

        finally:
            self.active_operations -= 1

    def perform_refueling(self, aircraft, duration, mode):
        """Perform timed refuelling once the stand is clear."""
        self.wait_for_clearance(aircraft, f"Waiting for refuelling clearance: {mode}")

        self.active_operations += 1
        self.active_refueling += 1

        try:
            aircraft.perform_timed_activity(mode, duration)

        finally:
            self.active_operations -= 1
            self.active_refueling -= 1

    def perform_turnaround(self, aircraft: Aircraft) -> None:
        """Sequence hydrogen tasks and join concurrent handling and energy branches for other aircraft."""
        start_time = self.env.now()
        aircraft.service_start_time = start_time

        if aircraft.info.type == "Hydrogen":
            self.perform_hydrogen_turnaround(aircraft)

        else:
            self.perform_parallel_turnaround(aircraft)

        aircraft.service_finish_time = self.env.now()

    def perform_hydrogen_handling_block(self, aircraft, tasks):
        """Run concurrent stand activities and wait for all of them to finish."""
        events = sorted(
            (offset, starting, label)
            for label, start, finish in tasks if finish > start
            for offset, starting in ((start, True), (finish, False))
        )
        self.wait_for_clearance(aircraft, "Waiting for hydrogen handling clearance")
        self.active_operations += 1
        try:
            with ExitStack() as block:
                activities = {}
                previous = 0
                for offset, starting, label in events:
                    if offset > previous:
                        aircraft.hold(offset - previous, mode="Hydrogen ground handling")
                        previous = offset
                    if starting:
                        activity = block.enter_context(ExitStack())
                        activity.enter_context(self.env.results.interval(
                            aircraft, "activity", label, branch=label,
                        ))
                        activities[label] = (activity, offset)
                        aircraft.task_timings[label] = dict(
                            start=self.env.now(), finish=None, duration=None,
                        )
                    else:
                        activity, start = activities.pop(label)
                        activity.close()
                        duration = offset - start
                        aircraft.task_timings[label].update(finish=self.env.now(), duration=duration)
        finally:
            self.active_operations -= 1

    def perform_hydrogen_turnaround(self, aircraft):
        """Finish pre-fuel work before service, and resume handling after clearance."""
        turnaround = self.env.turnaround_config

        deboarding = aircraft.service_durations["passenger_deboarding"]
        boarding = aircraft.service_durations["passenger_boarding"]
        profile_code = handling_profile_code(
            turnaround, aircraft.info.code, getattr(aircraft.info, "model", "")
        )
        profile = turnaround.get("hydrogen_ground_tasks_by_code", {}).get(profile_code)
        if profile is None:
            self.perform_operation(aircraft, deboarding, "Passenger deboarding")
        else:
            sampled_profile = {key: aircraft.service_durations[key] for key in profile}
            pre, post = hydrogen_ground_blocks(sampled_profile, deboarding, boarding)
            self.perform_hydrogen_handling_block(aircraft, pre)

        aircraft.refueling_recharging_module()

        remaining = finite_quantity(
            aircraft.service_durations["remaining_operations_time_min"],
            "remaining_operations_time_min",
        )

        if remaining > 0:
            self.perform_operation(aircraft, remaining, "Remaining turnaround operations")

        if profile is None:
            self.perform_operation(aircraft, boarding, "Passenger boarding")
        else:
            self.perform_hydrogen_handling_block(aircraft, post)

    def perform_parallel_turnaround(self, aircraft):
        """Request energy at stairs-ready, then wait for both complete branches."""
        profile_code = handling_profile_code(
            self.env.turnaround_config, aircraft.info.code, getattr(aircraft.info, "model", "")
        )
        settings = self.env.turnaround_config["parallel_handling_by_code"].get(profile_code)
        if settings is None:
            raise ValueError(f"No ground-handling profile for handling code {profile_code}")

        record = dict(
            aircraft_key=aircraft.result_key,
            aircraft_id=str(aircraft.info.id),
            aircraft_type=aircraft.info.type,
            gate_id=self.gate_id,
            turnaround_start_min=float(self.env.now()),
            handling_profile_code=profile_code,
            # The sampled handling total includes stair attachment and removal.
            **{
                **settings,
                "critical_path_total_min": aircraft.service_durations["critical_path_total_min"],
            },
            critical_path_expected_min=expected_duration(settings["critical_path_total_min"]),
            handling_start_min=None,
            stairs_attached_min=None,
            stairs_removal_start_min=None,
            handling_end_min=None,
            energy_branch_start_min=None,
            energy_branch_end_min=None,
            ready_min=None,
        )

        aircraft.parallel_turnaround = record
        self.env.results.turnaround_branches.append(record)

        handling = GroundHandling(aircraft=aircraft, gate=self, record=record, env=self.env)

        aircraft.wait((handling.stairs_ready, True), mode="Waiting for stairs to be attached")

        record["energy_branch_start_min"] = float(self.env.now())

        aircraft._recording_branch = "energy"

        try:
            aircraft.refueling_recharging_module()

        finally:
            aircraft._recording_branch = "main"

        record["energy_branch_end_min"] = float(self.env.now())

        aircraft.wait((handling.done, True), mode="Waiting for ground-handling critical path")

        record["ready_min"] = float(self.env.now())

    def process(self) -> None:
        """Admit waiting aircraft and coordinate service at this gate."""
        while True:
            while len(self.gate_waiting_queue) == 0:
                self.passivate()

            if not self.assignable or self.env.airport.is_gate_restricted(self) or self.is_blocked:
                self.passivate()
                continue

            aircraft = self.env.airport.select_waiting_aircraft_for_gate(self)

            if aircraft is None:
                self.passivate()
                continue

            self.gate_waiting_queue.remove(aircraft)

            self.assign_aircraft(aircraft)

            if self.current_aircraft is None:
                raise ValueError(
                    f"Gate {self.gate_id} was not assigned an aircraft, but process continued."
                )

            self.current_aircraft.activate()

            self.passivate()

            self.release_aircraft()

    def __repr__(self) -> str:
        """Return a string representation of the gate."""
        return f"<Gate(id={self.gate_id}, type={self.type})>"

    def suspend_occupancy(self):
        """End physical occupancy while retaining the gate reservation."""
        if self._occupied_since is not None:
            self.total_occupied_time += self.env.now() - self._occupied_since

            if self.physical_intervals:
                self.physical_intervals[-1]["end_min"] = float(self.env.now())

            self._occupied_since = None


class GroundHandling(sim.Component):
    """Ground-handling critical path concurrent with aircraft energy service."""

    def setup(self, aircraft, gate, record):
        """Initialize the ground-handling branch."""
        self.aircraft = aircraft
        self.gate = gate
        self.record = record

        self.stairs_ready = sim.State(
            f"stairs_ready_{aircraft.result_key}", value=False, monitor=False, env=self.env
        )
        self.done = sim.State(
            f"handling_done_{aircraft.result_key}", value=False, monitor=False, env=self.env
        )

    def wait_for_constraint(self, duration, reason, affected_gates=None):
        """Wait for a ground-handling constraint and record the delay."""
        ac = self.aircraft

        with self.env.results.interval(
            ac,
            "constraint_wait",
            reason,
            context=self.env.results.wait_context(ac, affected_gates),
            branch="ground_handling",
        ):
            self.hold(duration, mode=reason)

        ac.constraint_wait_times[reason] = ac.constraint_wait_times.get(reason, 0.0) + duration

    def activity(self, label, duration):
        """Perform and record one ground-handling activity."""
        ac = self.aircraft

        timing = {"start": float(self.env.now()), "finish": None, "duration": None}
        ac.task_timings[label] = timing

        with self.env.results.interval(
            ac, "activity", label, context={"gate_id": self.gate.gate_id}, branch="ground_handling"
        ):
            self.hold(duration, mode=label)

        timing.update(
            finish=float(self.env.now()), duration=float(self.env.now()) - timing["start"]
        )

    def process(self):
        """Execute the parallel ground-handling critical path."""
        gate = self.gate
        ac = self.aircraft
        record = self.record

        gate.wait_for_clearance(ac, "Waiting for ground-handling clearance", actor=self)

        if gate.parallel_handling is not None:
            raise RuntimeError(f"Gate {gate.gate_id} already has an aggregate handling branch")

        gate.parallel_handling = self
        gate.active_operations += 1

        try:
            record["handling_start_min"] = float(self.env.now())

            self.activity("Attach passenger stairs/bridge", record["stairs_attach_min"])

            # Signal the energy branch when the stairs are ready.
            record["stairs_attached_min"] = float(self.env.now())
            self.stairs_ready.set(True)

            self.activity(
                "Ground-handling critical path",
                record["critical_path_total_min"]
                - record["stairs_attach_min"]
                - record["stairs_remove_min"],
            )

            record["stairs_removal_start_min"] = float(self.env.now())

            self.activity("Remove passenger stairs/bridge", record["stairs_remove_min"])

            record["handling_end_min"] = float(self.env.now())

        finally:
            gate.active_operations -= 1

            gate.parallel_handling = None

        self.done.set(True)
