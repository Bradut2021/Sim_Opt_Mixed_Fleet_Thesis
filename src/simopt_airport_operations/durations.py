"""Parse, validate and sample turnaround durations in minutes."""

import math


FIELDS = {
    "fixed": ("value",),
    "uniform": ("minimum", "maximum"),
    "triangular": ("minimum", "mode", "maximum"),
}


def handling_profile_code(turnaround, code, model=""):
    """Select a handling-time proxy while retaining the dimensional aircraft code."""
    name = " ".join(str(model or "").casefold().split())
    for configured_model, profile_code in turnaround.get("handling_code_by_model", {}).items():
        if name == " ".join(configured_model.casefold().split()):
            return profile_code
    return code


def validate_duration(settings, context="duration"):
    """Validate a fixed number or explicit distribution without drawing a sample."""
    def number(value, label):
        try:
            result = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must be finite and nonnegative") from error
        if isinstance(value, bool) or not math.isfinite(result) or result < 0:
            raise ValueError(f"{label} must be finite and nonnegative")
        return result

    if not isinstance(settings, dict):
        return number(settings, context)
    kind = str(settings.get("distribution", "")).lower()
    if kind not in FIELDS or set(settings) != {"distribution", *FIELDS.get(kind, ())}:
        raise ValueError(f"{context}: provide fixed, uniform or triangular parameters")
    parsed = {"distribution": kind}
    parsed.update({key: number(settings[key], f"{context}.{key}") for key in FIELDS[kind]})
    if kind in ("uniform", "triangular") and parsed["minimum"] > parsed["maximum"]:
        raise ValueError(f"{context}: minimum must not exceed maximum")
    if kind == "triangular" and not parsed["minimum"] <= parsed["mode"] <= parsed["maximum"]:
        raise ValueError(f"{context}: require minimum <= mode <= maximum")
    return parsed


def duration_bounds(settings):
    """Return the configured minimum and maximum duration."""
    spec = validate_duration(settings)
    if not isinstance(spec, dict):
        return spec, spec
    kind = spec["distribution"]
    if kind == "fixed":
        return spec["value"], spec["value"]
    return spec["minimum"], spec["maximum"]


def expected_duration(settings):
    """Return the distribution mean used for planning."""
    # Use the distribution mean for gate forecasts.
    spec = validate_duration(settings)
    if not isinstance(spec, dict):
        return spec
    kind = spec["distribution"]
    if kind == "fixed":
        return spec["value"]
    if kind == "uniform":
        return (spec["minimum"] + spec["maximum"]) / 2
    return (spec["minimum"] + spec["mode"] + spec["maximum"]) / 3


def sample_duration(settings, rng):
    """Draw a service duration once, accepting a mode at either triangular endpoint."""
    spec = validate_duration(settings)
    if not isinstance(spec, dict):
        return spec
    kind = spec["distribution"]
    if kind == "fixed":
        return spec["value"]
    if kind == "uniform":
        return rng.uniform(spec["minimum"], spec["maximum"])
    if spec["minimum"] == spec["maximum"]:
        return spec["minimum"]
    return rng.triangular(spec["minimum"], spec["maximum"], spec["mode"])


def sample_turnaround_durations(turnaround, hydrogen_phases, aircraft_type, code, rng_for):
    """Pre-sample one aircraft's work using an independent keyed stream per task."""
    if aircraft_type != "Hydrogen":
        profile = turnaround["parallel_handling_by_code"].get(code)
        if profile is None:
            raise ValueError(f"No ground-handling profile for aircraft code {code}")
        key = "critical_path_total_min"
        return {key: sample_duration(profile[key], rng_for(key))}
    passenger = turnaround["hydrogen_passenger_by_code"].get(code)
    if passenger is None:
        raise ValueError(f"No hydrogen passenger profile for aircraft code {code}")
    specs = dict(passenger)
    specs.update(turnaround.get("hydrogen_ground_tasks_by_code", {}).get(code, {}))
    specs["remaining_operations_time_min"] = turnaround.get("remaining_operations_time_min", 0.0)
    result = {key: sample_duration(spec, rng_for(key)) for key, spec in specs.items()}
    for phase, spec in hydrogen_phases.items():
        result[f"hydrogen_phase_{phase}"] = fixed_fuel_duration(spec, f"hydrogen.{phase}")
    return result


def fixed_fuel_duration(settings, context="fuel phase"):
    """Reject stochastic fuel overheads while accepting fixed legacy formats."""
    low, high = duration_bounds(settings)
    if low != high:
        raise ValueError(f"{context}: refuelling phase durations must be fixed")
    return low
