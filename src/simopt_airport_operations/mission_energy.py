"""Calculate mission fuel and battery uplift."""
import math


def hydrogen_mass_kg(reference_kg, reference_lhv, hydrogen_lhv, *,
                     propulsion, conventional_spfc=None, fuel_cell_spfc=None):
    """Convert reference fuel mass to hydrogen uplift and round up to whole kilograms."""
    if propulsion not in ('combustion', 'fuel_cell'):
        raise ValueError('Hydrogen propulsion must be combustion or fuel_cell')
    values = (reference_kg, reference_lhv, hydrogen_lhv)
    if any(isinstance(v, bool) or not math.isfinite(v) for v in values):
        raise ValueError('Mission fuel and heating values must be finite numbers')
    if reference_kg < 0 or reference_lhv <= 0 or hydrogen_lhv <= 0:
        raise ValueError('Mission fuel must be nonnegative and heating values positive')

    if propulsion == 'fuel_cell':
        for value in (conventional_spfc, fuel_cell_spfc):
            if (value is None or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError('Propulsion SPFC values must be finite and positive')
        # Scale reference fuel mass by the fuel-cell-to-conventional SPFC ratio.
        hydrogen = reference_kg * (fuel_cell_spfc / conventional_spfc)
    else:
        hydrogen = reference_kg * reference_lhv / hydrogen_lhv

    return math.ceil(hydrogen)


def reference_mission_fuel_kg(distance_km, speed_kmh, taxi_kg_per_min, air_kg_per_min,
                               taxi_allowance_min, airborne_allowance_min,
                               consumption_multiplier=1):
    """Calculate reference fuel from routed distance and configured phase allowances."""
    values = (distance_km, speed_kmh, taxi_kg_per_min, air_kg_per_min,
              taxi_allowance_min, airborne_allowance_min, consumption_multiplier)
    if any(isinstance(value, bool) or not math.isfinite(value) for value in values):
        raise ValueError('Reference fuel inputs must be finite numbers')
    if (speed_kmh <= 0 or air_kg_per_min <= 0
            or any(value < 0 for value in (distance_km, taxi_kg_per_min,
                   taxi_allowance_min, airborne_allowance_min, consumption_multiplier))):
        raise ValueError('Reference fuel rates/speed must be positive and other inputs nonnegative')
    airborne = airborne_allowance_min + 60 * distance_km / speed_kmh
    return (taxi_allowance_min * taxi_kg_per_min + airborne * air_kg_per_min) * consumption_multiplier


def hybrid_battery_uplift_kwh(distance_km, electric_range_km, battery_capacity_kwh,
                             min_soc, max_soc, fixed_kwh, kwh_per_km,
                             consumption_multiplier=1):
    """Calculate battery uplift for the electric leg, capped by the usable SoC window."""
    values = (distance_km, electric_range_km, battery_capacity_kwh, min_soc,
              max_soc, fixed_kwh, kwh_per_km, consumption_multiplier)
    if any(isinstance(value, bool) or not math.isfinite(value) for value in values):
        raise ValueError('Hybrid battery inputs must be finite numbers')
    if battery_capacity_kwh <= 0 or electric_range_km <= 0:
        raise ValueError('Battery capacity and electric range must be positive')
    if not 0 <= min_soc < max_soc <= 1:
        raise ValueError('Hybrid SOC limits must satisfy 0 <= minimum < maximum <= 1')
    if any(value < 0 for value in (distance_km, fixed_kwh, kwh_per_km, consumption_multiplier)):
        raise ValueError('Hybrid distance and electric consumption must be nonnegative')
    electric_distance = min(distance_km, electric_range_km)
    required = (fixed_kwh + kwh_per_km * electric_distance) * consumption_multiplier
    usable = battery_capacity_kwh * (max_soc - min_soc)
    if required > usable + 1e-8:
        raise ValueError('Electric leg exceeds usable hybrid battery energy')
    return min(math.ceil(required), usable)
