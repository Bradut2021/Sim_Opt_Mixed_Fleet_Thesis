"""Check hybrid mission uplift against delivered electricity and fuel."""
from copy import deepcopy
import csv

import pytest

from simopt_airport_operations.schedule_adapter import load_catalogue, mission_fields


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize('scenario', ['on-stand', 'remote'])
@pytest.mark.parametrize('distance,battery,saf,target_soc', [(100, 550, 0, 61.25), (400, 1000, 844, 95)])
def test_hybrid_reaches_mission_target_then_serves_only_required_saf(
        simulation_config, simulation_run, tmp_path, scenario, distance, battery, saf, target_soc):
    config = deepcopy(simulation_config)
    config['simulation']['duration_hours'] = 8
    settings = config['schedule_generation']
    aircraft, routes, _ = load_catalogue(settings)
    routes['TEST'] = {'distance_km': distance}
    fields = mission_fields('HEART-H', 'TEST', 'TEST', aircraft, routes, settings)
    row = dict({'Aircraft Registration': 'HYBRID-TEST', 'Arrival Time': '08:20',
                'Departure Time': '10:20'}, **fields)
    schedule = tmp_path / 'hybrid.csv'
    with schedule.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    config['input_files']['flight_schedule'] = str(schedule)
    output = simulation_run(f'hybrid_{distance}_{scenario}', config, scenario, parent=tmp_path)
    actual, = read(output / 'aircraft_results.csv')
    assert actual['completed'] == 'True'
    assert float(actual['electric_required_kwh']) == battery
    assert float(actual['electric_delivered_kwh']) == pytest.approx(battery)
    assert float(actual['saf_required_kg']) == saf
    assert float(actual['saf_delivered_kg']) == pytest.approx(saf)
    services = read(output / 'energy_services.csv')
    charge, = [row for row in services if row['energy_type'] == 'electric']
    assert float(charge['initial_soc_pct']) == pytest.approx(20)
    assert float(charge['battery_capacity_kwh']) == pytest.approx(1000 / 0.75)
    assert float(charge['target_soc_pct']) == pytest.approx(target_soc)
    assert float(charge['physical_soc_pct']) == pytest.approx(target_soc)
    assert float(charge['waived_at_cutoff_kwh']) == pytest.approx(0)
    if saf:
        fuel, = [row for row in services if row['energy_type'] == 'saf']
        assert float(fuel['transfer_start_min']) >= float(charge['service_end_min'])
        assert float(fuel['planned_transfer_min']) == pytest.approx(saf / float(fuel['effective_rate_per_min']))
    else:
        assert len(services) == 1
    summary, = read(output / 'run_summary.csv')
    assert float(summary['truck_inventory_balance_error_max']) == pytest.approx(0, abs=1e-7)
    assert float(summary['reservation_overlap_min']) == pytest.approx(0, abs=1e-7)
