import json
import math
import random
import re
from datetime import datetime
from datetime import time as clock_time
from pathlib import Path

import numpy as np
import pandas as pd

from .durations import duration_bounds, validate_duration

from simopt_airport_operations.data_classes import (
    TruckFleetSettings,
    TrailerFleetSettings,
    TaxiMotionSegment,
    TaxiMotionSettings,
)


def calculate_taxi_motion(nodes, lengths_m, speed_limits_kph, turn_radii_m,
                          settings: TaxiMotionSettings):
    """Calculate edge speeds and traversal times for a taxi leg starting and ending at rest."""
    count = len(lengths_m)
    if (len(nodes) != count + 1 or len(speed_limits_kph) != count
            or len(turn_radii_m) != max(0, count - 1)):
        raise ValueError("Taxi motion arrays do not match the route")
    if count == 0:
        return ()
    for value in (*lengths_m, *speed_limits_kph):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("Taxi lengths and speed limits must be finite and positive")
    for radius in turn_radii_m:
        if radius is not None and (isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0):
            raise ValueError("A specified turn radius must be finite and positive")

    # Convert workbook speeds to SI units for the motion profile.
    caps = [value / 3.6 for value in speed_limits_kph]
    a, b = settings.acceleration_mps2, settings.braking_mps2
    speeds = [0.0]
    for i, radius in enumerate(turn_radii_m, start=1):
        limit = min(caps[i - 1], caps[i])
        if radius is not None:
            limit = min(limit, math.sqrt(settings.lateral_acceleration_mps2 * radius))
        speeds.append(limit)
    speeds.append(0.0)

    # Propagate acceleration limits forward and braking limits backward.
    for i, length in enumerate(lengths_m):
        speeds[i + 1] = min(speeds[i + 1], math.sqrt(speeds[i] ** 2 + 2 * a * length))
    for i in range(count - 1, -1, -1):
        speeds[i] = min(speeds[i], math.sqrt(speeds[i + 1] ** 2 + 2 * b * lengths_m[i]))

    segments = []
    radii = [None, *turn_radii_m, None]
    for i, length in enumerate(lengths_m):
        entry, leave = speeds[i], speeds[i + 1]
        # Solve for the peak speed reachable within this edge.
        peak = min(caps[i], math.sqrt((2 * a * b * length + b * entry ** 2 + a * leave ** 2) / (a + b)))
        peak = max(peak, entry, leave)
        accel_distance = max(0.0, (peak ** 2 - entry ** 2) / (2 * a))
        brake_distance = max(0.0, (peak ** 2 - leave ** 2) / (2 * b))
        cruise_distance = length - accel_distance - brake_distance
        if cruise_distance < -1e-7:
            raise ValueError("Infeasible taxi motion profile")
        segments.append(TaxiMotionSegment(
            from_node=nodes[i], to_node=nodes[i + 1], distance_m=length,
            speed_limit_mps=caps[i], entry_speed_mps=entry,
            peak_speed_mps=peak, exit_speed_mps=leave,
            acceleration_s=(peak - entry) / a,
            cruise_s=max(0.0, cruise_distance) / peak,
            braking_s=(peak - leave) / b,
            entry_turn_radius_m=radii[i], exit_turn_radius_m=radii[i + 1],
        ))
    return tuple(segments)


def get_project_root() -> Path:
    """Return the project root path."""
    return Path(__file__).parent.parent.parent


def resolve_input_file(file_name: str | Path) -> Path:
    """Resolve an input filename or an absolute path used by the simulator."""
    supplied_path = Path(file_name)

    candidates = (
        supplied_path,
        get_project_root() / supplied_path,
        get_project_root() / "data" / "input" / supplied_path,
    )

    for file_path in candidates:
        if file_path.is_file():
            return file_path

    raise FileNotFoundError(
        f"Input file {str(file_name)!r} was not found. Place it in "
        f"{get_project_root() / 'data' / 'input'} or provide an absolute path."
    )


def _read_excel_sheet_case_insensitive(file_path: Path, sheet_name: str) -> pd.DataFrame:
    """Read a sheet without requiring its capitalisation to match exactly."""
    with pd.ExcelFile(file_path) as workbook:
        available_sheets = {str(name).strip().casefold(): name for name in workbook.sheet_names}

        actual_sheet_name = available_sheets.get(sheet_name.strip().casefold())

        if actual_sheet_name is None:
            raise ValueError(
                f"Sheet {sheet_name!r} was not found in {file_path.name}. "
                f"Available sheets: {workbook.sheet_names}."
            )

        return pd.read_excel(workbook, sheet_name=actual_sheet_name, dtype=str)


def load_simulation_config(file_name: str = "simulation_config.json") -> dict:
    """Load the simulation configuration from the project or input directory."""
    supplied_path = Path(file_name)

    candidates = (
        supplied_path,
        get_project_root() / supplied_path,
        get_project_root() / "data" / "input" / supplied_path,
    )

    for file_path in candidates:
        if file_path.is_file():
            with file_path.open(encoding="utf-8") as config_file:
                return json.load(config_file)

    raise FileNotFoundError(f"Simulation configuration file {file_name!r} was not found.")


def get_data_from_flight_schedule(file_name: str, sheet_name: str = "Schedule") -> pd.DataFrame:
    """Load the flight schedule as a DataFrame."""
    file_path = resolve_input_file(file_name)

    suffix = file_path.suffix.lower()

    if suffix == ".xlsx":
        flight_schedule = _read_excel_sheet_case_insensitive(file_path, sheet_name)

    elif suffix == ".csv":
        flight_schedule = pd.read_csv(file_path, sep=",", dtype=str, encoding="utf-8-sig")

    else:
        raise ValueError(f"File format {suffix} not supported, use .csv or .xlsx.")

    required = {"Aircraft Registration", "Arrival Time", "Departure Time", "Aircraft Type"}

    missing = required - set(flight_schedule.columns)

    if missing:
        raise ValueError(f"Schedule is missing columns: {sorted(missing)}")

    return flight_schedule


def get_data_from_airport_gates(file_name, sheet_name="Gates"):
    """Load the workbook's gate data as a DataFrame."""
    file_path = resolve_input_file(file_name)

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(file_path, dtype=str)

    if suffix == ".xlsx":
        return _read_excel_sheet_case_insensitive(file_path, sheet_name)

    raise ValueError(f"File format {suffix} not supported, use .csv or .xlsx.")


def get_data_from_airport_layout(
    file_name: str | Path, sheet_name: str = "network_edges"
) -> pd.DataFrame:
    """Read the directed airport edge list from the airport workbook."""
    file_path = resolve_input_file(file_name)

    if file_path.suffix.lower() != ".xlsx":
        raise ValueError("Airport network data must be provided as an .xlsx file.")

    return _read_excel_sheet_case_insensitive(file_path, sheet_name)


def get_elapsed_time_from_start(
    time: str | datetime | clock_time, start_time: str | datetime
) -> int:
    """Return elapsed minutes, anchoring time-only values to the simulation start date."""
    start_time = pd.to_datetime(start_time)
    if isinstance(time, clock_time):
        time = datetime.combine(start_time.date(), time)
    elif isinstance(time, str) and TIME_ONLY.fullmatch(time):
        time = datetime.combine(start_time.date(), pd.to_datetime(time).time())
    else:
        time = pd.to_datetime(time)
    return int((time - start_time).total_seconds() / 60)


TIME_ONLY = re.compile(r"\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*")


def _truck_count(value, name, minimum):
    """Validate integer truck and depot capacity values."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")

    return value


def finite_quantity(value, name, *, positive=False):
    """Validate amounts/rates without accepting booleans, NaN or infinity."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not a boolean")

    try:
        result = float(value)

    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error

    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        qualifier = "positive" if positive else "nonnegative"

        raise ValueError(f"{name} must be finite and {qualifier}")

    return result


ENERGY_DEMAND_COLUMNS = {
    "saf_required_kg": (
        "SAF Required kg",
        "SAF Required (kg)",
    ),
    "hydrogen_required_kg": (
        "Hydrogen Required kg",
        "Hydrogen Required (kg)",
    ),
    "electric_required_kwh": (
        "Electric Required kWh",
        "Electric Required (kWh)",
    ),
}


AIRCRAFT_ENERGY_FIELDS = {
    "Conventional": {"saf_required_kg"},
    "Hydrogen": {"hydrogen_required_kg"},
    "Electric": {"electric_required_kwh"},
    "Hybrid-electric": {
        "saf_required_kg",
        "electric_required_kwh",
    },
}


def parse_energy_requirements(row, aircraft_type, label="Aircraft"):
    """Parse the requested uplift for each active energy carrier."""
    if aircraft_type not in AIRCRAFT_ENERGY_FIELDS:
        raise ValueError(f"{label}: unknown Aircraft Type {aircraft_type!r}")

    columns = {str(key).strip().casefold(): value for key, value in row.items()}

    result = {}

    for field, aliases in ENERGY_DEMAND_COLUMNS.items():
        names = (field, *aliases)

        matches = [columns[name.casefold()] for name in names if name.casefold() in columns]

        if len(matches) > 1:
            raise ValueError(f"{label}: duplicate aliases for {aliases[0]}")

        value = matches[0] if matches else None

        active = field in AIRCRAFT_ENERGY_FIELDS[aircraft_type]

        if input_text(value) == "":
            if active:
                raise ValueError(f"{label}: enter {aliases[0]} explicitly (zero means no service)")

            quantity = 0.0

        else:
            quantity = finite_quantity(value, f"{label}: {aliases[0]}")

        if not active and quantity != 0:
            raise ValueError(f"{label}: {aircraft_type} cannot request {aliases[0]}")

        result[field] = quantity

    return result


def parse_truck_fleet_settings(kind, data, gate_ids=None) -> TruckFleetSettings:
    """Convert explicit mass/power settings to inventory units per minute."""
    if kind not in {"saf", "hydrogen", "electric"}:
        raise ValueError(f"Unknown energy fleet: {kind}")

    electric = kind == "electric"

    capacity_key = "capacity_kwh" if electric else "capacity_kg"

    initial_key = "initial_quantity_kwh" if electric else "initial_quantity_kg"

    rate_key = "charging_power_kw" if electric else "delivery_rate_kg_per_min"

    depot_rate_key = "depot_charging_power_kw" if electric else "depot_refill_rate_kg_per_min"

    required = {"count", "depot_id", "depot_capacity", capacity_key, rate_key, depot_rate_key}

    allowed = required | {initial_key, "vehicle_overrides", "trailers", "replenish_below_fraction"}

    if not isinstance(data, dict) or not required <= set(data) or set(data) - allowed:
        raise ValueError(
            f"{kind}: require {sorted(required)}; "
            f"optional {sorted(allowed - required)}. "
            "Remove the old depot_turnaround_min: "
            "replenishment now uses quantity/rate."
        )

    count = _truck_count(data["count"], f"{kind}.count", 0)

    depot = input_text(data["depot_id"])

    if not depot:
        raise ValueError(f"Missing {kind} depot_id")

    def vehicle_values(values, name):
        """Parse inventory and delivery settings for one truck specification."""
        capacity = finite_quantity(values[capacity_key], f"{name}.{capacity_key}", positive=True)

        initial = finite_quantity(values.get(initial_key, capacity), f"{name}.{initial_key}")

        if initial > capacity:
            raise ValueError(f"{name}: initial inventory exceeds capacity")

        rate = finite_quantity(values[rate_key], f"{name}.{rate_key}", positive=True)

        # Convert charging power in kW to kWh per simulation minute.
        return dict(
            capacity=capacity,
            initial_quantity=initial,
            delivery_rate_per_min=(rate / 60.0 if electric else rate),
        )

    values = vehicle_values(data, kind)

    depot_rate = finite_quantity(data[depot_rate_key], f"{kind}.{depot_rate_key}", positive=True)

    overrides = data.get("vehicle_overrides", {})

    ids = {f"{kind.upper()}_{index:02}" for index in range(1, count + 1)}

    if not isinstance(overrides, dict) or set(overrides) - ids:
        raise ValueError(f"{kind}.vehicle_overrides keys must be existing truck IDs: {sorted(ids)}")

    parsed_overrides = {}

    for truck_id, override in overrides.items():
        if not isinstance(override, dict) or set(override) - {capacity_key, initial_key, rate_key}:
            raise ValueError(f"{truck_id}: override only {capacity_key}, {initial_key}, {rate_key}")

        parsed_overrides[truck_id] = vehicle_values(dict(data, **override), truck_id)

    trailer_settings = None
    if "trailers" in data:
        if electric:
            raise ValueError("Detachable fuel trailers are supported for SAF and hydrogen only")
        options = data["trailers"]
        allowed_trailer = {
            "count",
            "swap_time_min",
            "offsite_refill_time_min",
            "refill_capacity",
            "idle_return_fraction",
        }
        if (
            not isinstance(options, dict)
            or "count" not in options
            or set(options) - allowed_trailer
        ):
            raise ValueError(f"{kind}.trailers requires count; accepts {sorted(allowed_trailer)}")
        trailer_count = _truck_count(options["count"], f"{kind}.trailers.count", 1 if count else 0)
        if trailer_count < count:
            raise ValueError(
                f"{kind}.trailers.count must be at least the tractor count; add spare trailers for swapping"
            )
        refill_capacity = _truck_count(
            options.get("refill_capacity", max(1, trailer_count)),
            f"{kind}.trailers.refill_capacity",
            1,
        )
        refill_time = options.get("offsite_refill_time_min", 100.0)
        if refill_time is not None:
            refill_time = finite_quantity(refill_time, f"{kind}.trailers.offsite_refill_time_min")
        threshold = finite_quantity(
            options.get("idle_return_fraction", 0.5), f"{kind}.trailers.idle_return_fraction"
        )
        if threshold > 1:
            raise ValueError("Trailer idle_return_fraction must be between 0 and 1")
        if values["initial_quantity"] != values["capacity"] or any(
            v["capacity"] != values["capacity"] or v["initial_quantity"] != values["capacity"]
            for v in parsed_overrides.values()
        ):
            raise ValueError(
                "Trailer fleets start full and use one capacity per fuel type; override delivery rates only"
            )
        trailer_settings = TrailerFleetSettings(
            count=trailer_count,
            refill_capacity=refill_capacity,
            swap_time_min=finite_quantity(
                options.get("swap_time_min", 5.0), f"{kind}.trailers.swap_time_min"
            ),
            offsite_refill_time_min=refill_time,
            idle_return_fraction=threshold,
        )

    return_fraction = finite_quantity(
        data.get(
            "replenish_below_fraction",
            trailer_settings.idle_return_fraction if trailer_settings else 0.5,
        ),
        f"{kind}.replenish_below_fraction",
    )
    if return_fraction > 1:
        raise ValueError(f"{kind}.replenish_below_fraction must be between 0 and 1")

    return TruckFleetSettings(
        count=count,
        depot_id=depot,
        depot_capacity=_truck_count(data["depot_capacity"], f"{kind}.depot_capacity", 1),
        depot_rate_per_min=(depot_rate / 60.0 if electric else depot_rate),
        vehicle_overrides=parsed_overrides,
        trailers=trailer_settings,
        replenish_below_fraction=return_fraction,
        **values,
    )


def parse_aircraft_code(value, context="Aircraft"):
    """Parse and validate the aircraft dimensional code."""
    code = input_text(value).upper()
    if code not in {"A", "B", "C", "D", "E", "F"}:
        raise ValueError(f"{context}: supply Aircraft Code (A-F); received {value!r}")
    return code


def parse_handling_code_by_model(settings=None):
    """Validate explicit aircraft-model exceptions to size-based handling times."""
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("turnaround.handling_code_by_model must map aircraft model names to codes A-F")
    parsed, names = {}, set()
    for model, code in settings.items():
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Handling overrides require nonempty aircraft model names")
        model = " ".join(model.split())
        normalized = model.casefold()
        if normalized in names:
            raise ValueError(f"Duplicate handling override for aircraft model {model!r}")
        names.add(normalized)
        parsed[model] = parse_aircraft_code(code, f"Handling override for {model}")
    return parsed


def parse_hydrogen_passenger_by_code(turnaround):
    """Validate sequential passenger timings by size, in minutes."""
    tasks = ("passenger_deboarding", "passenger_boarding")
    def validate(value, context):
        if not isinstance(value, dict):
            raise ValueError(f"{context} must be a distribution object")
        return validate_duration(value, context)

    supplied = turnaround.get("hydrogen_passenger_by_code", {})
    if not isinstance(supplied, dict) or set(supplied) - set("ABCDEF"):
        raise ValueError(
            "turnaround.hydrogen_passenger_by_code must map codes A-F to passenger profiles"
        )
    baseline = {
        "passenger_deboarding": {"distribution": "uniform", "minimum": 8.0, "maximum": 12.0},
        "passenger_boarding": {"distribution": "uniform", "minimum": 12.0, "maximum": 18.0},
    }
    baseline = {
        task: validate(turnaround.get(task, default), f"turnaround.{task}")
        for task, default in baseline.items()
    }
    profiles = {
        code: {
            task: {
                name: (value if name == "distribution" else value * factor)
                for name, value in spec.items()
            }
            for task, spec in baseline.items()
        }
        for code, factor in (("A", 0.5), ("B", 0.75), ("C", 1.0))
    }
    for code, profile in supplied.items():
        if not isinstance(profile, dict) or set(profile) != set(tasks):
            raise ValueError(
                f"Hydrogen passenger profile {code} requires both boarding and deboarding distributions"
            )
        profiles[code] = {
            task: validate(profile[task], f"hydrogen_passenger_by_code.{code}.{task}")
            for task in tasks
        }
    return profiles


def parse_hydrogen_ground_tasks(turnaround):
    """Validate optional task durations for the sequential hydrogen handling blocks."""
    profiles = turnaround.get("hydrogen_ground_tasks_by_code", {})
    fields = {"galley_service_min", "cabin_cleaning_min", "unloading_min", "loading_min"}
    if not isinstance(profiles, dict) or set(profiles) - set(turnaround["hydrogen_passenger_by_code"]):
        raise ValueError("Hydrogen ground tasks require a matching passenger profile by code")
    parsed = {}
    for code, profile in profiles.items():
        if not isinstance(profile, dict) or set(profile) != fields:
            raise ValueError(f"Hydrogen ground tasks for {code} require {sorted(fields)}")
        parsed[code] = {
            field: validate_duration(value, f"hydrogen_ground_tasks_by_code.{code}.{field}")
            for field, value in profile.items()
        }
    return parsed


def hydrogen_ground_blocks(profile, deboarding_min, boarding_min):
    """Return the pre/post-fuel tasks as label, start and finish."""
    return (
        (
            ("Passenger deboarding", 0, deboarding_min),
            ("Galley service", 0, profile["galley_service_min"]),
            ("Cabin cleaning", deboarding_min, deboarding_min + profile["cabin_cleaning_min"]),
            ("Forward/aft baggage unloading", 0, profile["unloading_min"]),
        ),
        (
            ("Passenger boarding", 0, boarding_min),
            ("Forward/aft baggage loading", 0, profile["loading_min"]),
        ),
    )


def parse_parallel_handling_by_code(settings=None, code_c_settings=None):
    """Parse handling durations by size, including stand access setup and removal."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or set(settings) - set("ABCDEF"):
        raise ValueError(
            "turnaround.parallel_handling_by_code must map codes A-F to timing objects"
        )
    defaults = {
        "A": {"critical_path_total_min": 20.0, "stairs_attach_min": 1.0, "stairs_remove_min": 1.0},
        "B": {"critical_path_total_min": 25.0, "stairs_attach_min": 1.0, "stairs_remove_min": 1.0},
        "C": parse_parallel_handling_settings(code_c_settings),
    }
    for code, override in settings.items():
        if not isinstance(override, dict):
            raise ValueError(f"Handling settings for code {code} must be an object")
        if code not in defaults and "critical_path_total_min" not in override:
            raise ValueError(f"Code {code} requires an explicit critical_path_total_min")
        defaults[code] = parse_parallel_handling_settings({**defaults.get(code, {}), **override})
    return defaults


def parse_parallel_handling_settings(settings=None):
    """Read total handling time and stair attachment and removal durations."""
    defaults = {"critical_path_total_min": 40.0, "stairs_attach_min": 1.0, "stairs_remove_min": 1.0}

    if settings is None:
        settings = {}

    if not isinstance(settings, dict) or set(settings) - set(defaults):
        raise ValueError(f"turnaround.parallel_handling accepts only {sorted(defaults)}")

    values = {
        "critical_path_total_min": validate_duration(
            settings.get("critical_path_total_min", defaults["critical_path_total_min"]),
            "parallel_handling.critical_path_total_min",
        ),
        **{
            key: finite_quantity(settings.get(key, defaults[key]), f"parallel_handling.{key}")
            for key in ("stairs_attach_min", "stairs_remove_min")
        },
    }
    lower, _ = duration_bounds(values["critical_path_total_min"])
    if lower <= 0:
        raise ValueError("The critical path total must have strictly positive bounded support")
    if values["stairs_attach_min"] + values["stairs_remove_min"] > lower:
        raise ValueError("The critical path minimum must include stair attachment and removal")

    return values


def input_text(value):
    """Normalize spreadsheet values into stripped text."""
    return (
        ""
        if (value is None or (isinstance(value, float) and math.isnan(value)))
        else str(value).strip()
    )


def input_bool(value):
    """Convert spreadsheet-style boolean values into Python booleans."""
    text = input_text(value).lower()

    if text in {"true", "1", "yes"}:
        return True

    if text in {"false", "0", "no", ""}:
        return False

    raise ValueError(f"Expected TRUE or FALSE in Excel, got {value!r}")


def parse_electric_charging_settings(settings):
    """Validate the charging curve using fractional SoC thresholds."""
    if not isinstance(settings, dict) or settings.get("model") != "raf_cpcv":
        raise ValueError("electric_charging.model must be 'raf_cpcv'")
    result = dict(settings)
    if "minimum_power_soc" in settings:
        raise ValueError(
            "Remove obsolete minimum_power_soc; use termination_c_rate for the current-cutoff model"
        )
    result["termination_c_rate"] = finite_quantity(
        settings.get("termination_c_rate", 0.02),
        "electric_charging.termination_c_rate",
        positive=True,
    )
    for key in (
        "transition_soc",
        "max_target_soc",
        "default_max_c_rate",
        "profile_sample_interval_min",
    ):
        result[key] = finite_quantity(settings.get(key), f"electric_charging.{key}", positive=True)
    if not 0 < result["transition_soc"] < result["max_target_soc"] <= 1:
        raise ValueError("Require 0 < transition_soc < max_target_soc <= 1 (fractions)")

    if not isinstance(settings.get("aircraft_defaults", {}), dict):
        raise ValueError("electric_charging.aircraft_defaults must be an object")
    return result


def parse_aircraft_charging_inputs(row, aircraft_type, demand, settings, label):
    """Read battery and charging parameters from the schedule and configured defaults."""
    empty = dict(battery_max_capacity=None, state_of_charge=None, max_charge_c_rate=None)
    if demand["electric_required_kwh"] <= 0:
        return empty
    defaults = settings.get("aircraft_defaults", {}).get(aircraft_type, {})
    if not isinstance(defaults, dict):
        raise ValueError(f"{label}: aircraft charging defaults must be an object")

    def get_value(aliases, key, fallback=None):
        for alias in aliases:
            value = row.get(alias)
            if input_text(value) != "":
                return value
        if key in defaults:
            return defaults[key]
        if fallback is not None:
            return fallback
        raise ValueError(
            f"{label}: missing {aliases[0]}; supply it in the schedule or electric_charging.aircraft_defaults"
        )

    capacity = finite_quantity(
        get_value(
            ("Battery Capacity kWh", "battery_capacity_kwh", "battery_max_capacity"),
            "battery_capacity_kwh",
        ),
        f"{label}: battery capacity",
        positive=True,
    )
    soc = finite_quantity(
        get_value(("Arrival SoC %", "arrival_soc_pct", "state_of_charge"), "arrival_soc_pct"),
        f"{label}: Arrival SoC %",
    )
    c_rate = finite_quantity(
        get_value(
            ("Max Charging C-rate", "max_charge_c_rate"),
            "max_charge_c_rate",
            settings["default_max_c_rate"],
        ),
        f"{label}: charging C-rate",
        positive=True,
    )
    if not 0 <= soc <= 100:
        raise ValueError(f"{label}: Arrival SoC % must be between 0 and 100")
    target = soc / 100 + demand["electric_required_kwh"] / capacity
    if target > settings["max_target_soc"] + 1e-12:
        raise ValueError(
            f"{label}: requested charge targets {target:.2%}, above configured maximum {settings['max_target_soc']:.2%}; check uplift, capacity and arrival SoC"
        )
    return dict(battery_max_capacity=capacity, state_of_charge=soc, max_charge_c_rate=c_rate)
