"""Define the simulator's aircraft, vehicle and movement records."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import salabim as sim

    from simopt_airport_operations.aircraft import Aircraft
    from simopt_airport_operations.energy_trucks import FuelTruck


ELYSIAN_E9X = "Elysian E9X"


class AircraftInfo(NamedTuple):
    """Store the aircraft's schedule, dimensions and energy requirements."""

    id: str | int
    eta: float
    etd: float
    type: str
    code: str
    fuel_type: str
    battery_max_capacity: float | None
    saf_required_kg: float = 0.0
    hydrogen_required_kg: float = 0.0
    electric_required_kwh: float = 0.0
    max_charge_c_rate: float | None = None
    model: str = ""


@dataclass(frozen=True)
class ElectricChargingProfile:
    """Calculate constant-power charging and the taper to the cutoff current."""

    capacity_kwh: float
    start_soc: float
    quantity_kwh: float
    provider_power_kw: float
    max_c_rate: float
    transition_soc: float = 0.8
    max_target_soc: float = 1.0
    termination_c_rate: float = 0.02

    def __post_init__(self):
        for name in ("capacity_kwh", "provider_power_kw", "max_c_rate", "termination_c_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("start_soc", "quantity_kwh", "transition_soc", "max_target_soc"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < self.transition_soc < self.max_target_soc <= 1:
            raise ValueError("Require 0 < transition_soc < max_target_soc <= 1")
        if not 0 <= self.start_soc <= 1 or self.quantity_kwh < 0:
            raise ValueError("Starting SoC must be in [0,1]; uplift must be nonnegative")
        if self.target_soc > self.max_target_soc + 1e-12 and self.quantity_kwh > 0:
            raise ValueError("Requested target exceeds the configured maximum or battery capacity")
        if self.termination_c_rate >= self.plateau_power_kw / self.capacity_kwh:
            raise ValueError(
                "termination_c_rate must be below the selected plateau C-rate; check aircraft and charger limits"
            )

    @property
    def target_soc(self):
        """Return the requested departure SoC before the charging cutoff."""
        return self.start_soc + self.quantity_kwh / self.capacity_kwh

    @property
    def plateau_power_kw(self):
        return min(self.provider_power_kw, self.max_c_rate * self.capacity_kwh)

    @property
    def cutoff_power_kw(self):
        return self.termination_c_rate * self.capacity_kwh

    @property
    def cutoff_soc(self):
        return 1 - (1 - self.transition_soc) * self.cutoff_power_kw / self.plateau_power_kw

    @property
    def terminates_at_cutoff(self):
        return self.quantity_kwh > 0 and self.target_soc >= self.cutoff_soc - 1e-12

    @property
    def planned_delivered_kwh(self):
        return min(
            self.quantity_kwh, max(0.0, self.capacity_kwh * (self.cutoff_soc - self.start_soc))
        )

    @property
    def physical_end_soc(self):
        return self.start_soc + self.planned_delivered_kwh / self.capacity_kwh

    @property
    def completion_soc(self):
        # Record cutoff completion separately from physical SoC.
        return 1.0 if self.terminates_at_cutoff else self.physical_end_soc

    @property
    def waived_quantity_kwh(self):
        return max(0.0, self.quantity_kwh - self.planned_delivered_kwh)

    @property
    def cp_energy_kwh(self):
        return min(
            self.planned_delivered_kwh,
            self.capacity_kwh * max(0.0, self.transition_soc - self.start_soc),
        )

    @property
    def cp_duration_min(self):
        return 60 * self.cp_energy_kwh / self.plateau_power_kw

    @property
    def taper_start_soc(self):
        return self.start_soc + self.cp_energy_kwh / self.capacity_kwh

    @property
    def taper_time_constant_min(self):
        return 60 * self.capacity_kwh * (1 - self.transition_soc) / self.plateau_power_kw

    @property
    def cv_duration_min(self):
        # Integrate the power taper over the remaining charge.
        remaining = max(0.0, self.planned_delivered_kwh - self.cp_energy_kwh)
        if remaining <= 0:
            return 0.0
        fraction = remaining / (self.capacity_kwh * (1 - self.taper_start_soc))
        return -self.taper_time_constant_min * math.log1p(-fraction)

    @property
    def duration_min(self):
        return self.cp_duration_min + self.cv_duration_min

    def is_complete(self, elapsed_min):
        return elapsed_min >= self.duration_min or math.isclose(
            elapsed_min, self.duration_min, rel_tol=1e-12, abs_tol=1e-10
        )

    def delivered_kwh(self, elapsed_min):
        """Return cumulative energy delivered by the specified time in kWh."""
        elapsed = max(0.0, float(elapsed_min))
        if self.is_complete(elapsed):
            return self.planned_delivered_kwh
        if elapsed <= self.cp_duration_min:
            return self.plateau_power_kw * elapsed / 60
        # Use expm1 to resolve small transfers near the start of the taper.
        dt = elapsed - self.cp_duration_min
        tapered = (
            self.capacity_kwh
            * (1 - self.taper_start_soc)
            * -math.expm1(-dt / self.taper_time_constant_min)
        )
        return min(self.planned_delivered_kwh, self.cp_energy_kwh + tapered)

    def soc_at(self, elapsed_min):
        """Calculate battery SoC from the energy delivered so far."""
        return self.start_soc + self.delivered_kwh(elapsed_min) / self.capacity_kwh

    def power_kw(self, elapsed_min):
        if elapsed_min < 0 or self.is_complete(elapsed_min):
            return 0.0
        soc = self.soc_at(elapsed_min)
        return self.plateau_power_kw * min(1.0, (1 - soc) / (1 - self.transition_soc))

    def record_fields(self):
        return dict(
            charging_model="raf_cpcv_current_cutoff",
            battery_capacity_kwh=self.capacity_kwh,
            initial_soc_pct=100 * self.start_soc,
            target_soc_pct=100 * self.target_soc,
            transition_soc_pct=100 * self.transition_soc,
            aircraft_max_c_rate=self.max_c_rate,
            provider_power_kw=self.provider_power_kw,
            plateau_power_kw=self.plateau_power_kw,
            constant_power_min=self.cp_duration_min,
            taper_min=self.cv_duration_min,
            termination_c_rate=self.termination_c_rate,
            cutoff_power_kw=self.cutoff_power_kw,
            cutoff_soc_pct=100 * self.cutoff_soc,
            planned_delivered_kwh=self.planned_delivered_kwh,
            planned_waived_kwh=self.waived_quantity_kwh,
            planned_transfer_min=self.duration_min,
            effective_rate_per_min=self.plateau_power_kw / 60,
            average_rate_per_min=self.planned_delivered_kwh / self.duration_min
            if self.duration_min
            else 0.0,
        )


@dataclass(frozen=True)
class TaxiMotionSettings:
    """Store taxi speed, acceleration and braking limits in SI units."""

    acceleration_mps2: float = 0.4
    braking_mps2: float = 0.5
    lateral_acceleration_mps2: float = 0.92
    default_turn_radius_m: float = 30.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"taxi_dynamics.{name} must be finite and positive")


@dataclass(frozen=True)
class TaxiMotionSegment:
    """Acceleration, optional cruise and braking within one network edge. """

    from_node: str
    to_node: str
    distance_m: float
    speed_limit_mps: float
    entry_speed_mps: float
    peak_speed_mps: float
    exit_speed_mps: float
    acceleration_s: float
    cruise_s: float
    braking_s: float
    entry_turn_radius_m: float | None = None
    exit_turn_radius_m: float | None = None

    @property
    def duration_min(self) -> float:
        return (self.acceleration_s + self.cruise_s + self.braking_s) / 60.0


class AirportRoute(NamedTuple):
    """Store a route and its optional aircraft motion profile."""

    nodes: tuple[str, ...]
    distance_m: float
    duration_min: float
    motion_segments: tuple[TaxiMotionSegment, ...] = ()

    @property
    def edge_durations_min(self) -> tuple[float, ...]:
        """Use the same timings for gate estimates, reservations and execution."""
        if len(self.motion_segments) != max(0, len(self.nodes) - 1):
            raise ValueError("Aircraft route is missing its taxi motion profile")
        return tuple(segment.duration_min for segment in self.motion_segments)


class EnergyServiceType(str, Enum):
    """Energy service provided by a dedicated vehicle fleet."""

    SAF = "saf"
    HYDROGEN = "hydrogen"
    ELECTRIC = "electric"




@dataclass(frozen=True)
class TrailerFleetSettings:
    """Store trailer capacity, refill settings and supply-cycle duration."""

    count: int
    swap_time_min: float = 5.0
    offsite_refill_time_min: float | None = 100.0
    refill_capacity: int = 1
    idle_return_fraction: float = 0.5


@dataclass(frozen=True)
class TruckFleetSettings:
    """Store vehicle inventory and delivery rates in kg/min or kWh/min."""

    count: int
    depot_id: str
    depot_capacity: int
    capacity: float
    initial_quantity: float
    delivery_rate_per_min: float
    depot_rate_per_min: float
    vehicle_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    trailers: TrailerFleetSettings | None = None
    replenish_below_fraction: float = 0.5


@dataclass
class TruckServiceRequest:
    """Link an aircraft request to its truck and recorded event times."""

    request_id: int
    aircraft: Aircraft
    energy_type: EnergyServiceType
    gate_id: str
    requested_min: float
    assigned: sim.State
    arrived: sim.State
    released: sim.State
    quantity: float = 0.0
    delivery_rate_per_min: float | None = None
    transfer: dict | None = None
    inventory_event: dict | None = None
    outbound_route: AirportRoute | None = None
    truck: FuelTruck | None = None
    dispatched_min: float | None = None
    arrived_min: float | None = None
    service_start_min: float | None = None
    service_end_min: float | None = None
    released_min: float | None = None
    depot_arrival_min: float | None = None
    replenishment_start_min: float | None = None
    cycle_end_min: float | None = None
    service_completed: bool = False
    status: str = "queued"
    preassigned_truck: FuelTruck | None = None
    preassigned_min: float | None = None
    service_requested_min: float | None = None
    trailer_id: str | None = None
    return_destination: str | None = None
    return_reason: str | None = None
    return_start_min: float | None = None
    return_arrival_min: float | None = None

    @property
    def context(self):
        """Return request information used when recording simulation intervals."""
        return dict(
            truck_request_id=self.request_id,
            truck_id=(
                (self.truck or self.preassigned_truck).truck_id
                if (self.truck or self.preassigned_truck)
                else None
            ),
            energy_type=self.energy_type.value,
            gate_id=self.gate_id,
        )


@dataclass
class TaxiLegPlan:
    """Store the timed resource reservations for one taxi leg."""

    plan_id: int
    aircraft_key: int
    movement: str
    route: AirportRoute
    requested_min: float
    departure_min: float
    arrival_min: float
    actual_start_min: float | None = None
    actual_end_min: float | None = None
