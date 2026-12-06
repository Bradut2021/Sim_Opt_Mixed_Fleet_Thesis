"""Test single-visit mobile charger capacity and fixed charging."""
import csv
from copy import deepcopy

import pytest


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def small_charger_case(config, directory, chargers=1):
    """One electric aircraft needing 600 kWh, served by 400 kWh mobile chargers."""
    config = deepcopy(config)
    fleet = config['on_stand_trucks']['fleets']['electric']
    fleet.update(count=chargers, depot_capacity=chargers, capacity_kwh=400)
    config['simulation']['duration_hours'] = 6
    source = config['input_files']['flight_schedule']
    with open(source, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        flight = next(row for row in reader if float(row['Electric Required kWh'] or 0) > 0)
    assert float(flight['Electric Required kWh']) == 600
    schedule = directory / 'two_charges.csv'
    with schedule.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(flight)
    config['input_files']['flight_schedule'] = str(schedule)
    return config


@pytest.mark.parametrize('chargers', [1, 2])
def test_one_charger_must_carry_the_entire_request(simulation_config, simulation_run, tmp_path, chargers):
    config = small_charger_case(simulation_config, tmp_path, chargers)
    log = simulation_run('oversized_electric', config, parent=tmp_path, expected_success=False)
    assert "600.0 exceeds every electric truck's full capacity" in log


def test_fixed_charging_is_not_split_by_mobile_charger_capacity(
        simulation_config, simulation_run, tmp_path):
    config = small_charger_case(simulation_config, tmp_path)
    output = simulation_run('electric_fixed', config, 'remote', parent=tmp_path)
    service, = [row for row in read(output / 'energy_services.csv') if row['energy_type'] == 'electric']
    assert service['provider_type'] == 'fixed_charger'
    assert float(service['delivered_observed_quantity']) == pytest.approx(600)
