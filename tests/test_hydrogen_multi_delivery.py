"""Verify finite trailer visits, tractor substitution and total fuel accounting."""
import csv
from copy import deepcopy

import pytest


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def small_trailer_case(config, directory, tractors=1):
    """A feasible 1500 kg aircraft mission requiring two 1000 kg trailers."""
    config = deepcopy(config)
    fleet = config['on_stand_trucks']['fleets']['hydrogen']
    fleet.update(count=tractors, capacity_kg=1000)
    config['simulation']['duration_hours'] = 4
    source = config['input_files']['flight_schedule']
    with open(source, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields, flight = reader.fieldnames, next(reader)
    flight['Hydrogen Required kg'] = '1500'
    schedule = directory / 'two_deliveries.csv'
    with schedule.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(flight)
    config['input_files']['flight_schedule'] = str(schedule)
    return config


@pytest.mark.parametrize('tractors', [1, 2])
@pytest.mark.parametrize('assignment', ['arrival', 'request'])
def test_mobile_hydrogen_uses_successive_visits_with_real_stock(
        simulation_config, simulation_run, tmp_path, tractors, assignment):
    config = small_trailer_case(simulation_config, tmp_path, tractors)
    config['on_stand_trucks']['assignment_timing'] = assignment
    output = simulation_run(f'hydrogen_{tractors}_{assignment}', config, parent=tmp_path)
    services = read(output / 'energy_services.csv')
    assert [float(row['requested_quantity']) for row in services] == [1000, 500]
    assert sum(float(row['delivered_observed_quantity']) for row in services) == pytest.approx(1500)
    assert sum(float(row['planned_transfer_min']) for row in services) == pytest.approx(1500 / 84)
    # Check that both deliveries finish in order before departure.
    assert float(services[1]['transfer_start_min']) > float(services[0]['service_end_min'])
    aircraft, = read(output / 'aircraft_results.csv')
    assert aircraft['completed'] == 'True'
    assert float(aircraft['service_finish_min']) >= float(services[-1]['service_end_min'])
    assert float(aircraft['hydrogen_outstanding_kg']) == pytest.approx(0)

    missions = read(output / 'truck_missions.csv')
    assert len(missions) == 2
    assert missions[1]['assignment_source'] == 'continuation_workload'
    assert len({row['truck_id'] for row in missions}) == tractors
    assert len({row['trailer_id'] for row in missions}) == 2
    if tractors == 1:
        assert float(missions[1]['dispatched_min']) >= float(missions[0]['cycle_end_min'])
    else:
        assert float(missions[1]['dispatched_min']) < float(missions[0]['cycle_end_min'])

    phases = [row['phase'] for row in read(output / 'safety_zone_events.csv')
              if row['kind'] == 'hydrogen' and row['active'] == 'True']
    order = ['connection', 'initial_purging', 'chill-down', 'refueling', 'final_purging', 'disconnection']
    assert phases == order * 2
    overheads = [row for row in read(output / 'activity_log.csv')
                 if row['category'] == 'activity' and row['label'].startswith('Hydrogen ')
                 and row['label'] != 'Hydrogen refueling']
    assert sum(float(row['observed_duration_min']) for row in overheads) == pytest.approx(18)
    forecasts = [row for row in read(output / 'gate_resource_forecasts.csv')
                 if row['energy_type'] == 'hydrogen']
    assert forecasts and all(float(row['requested_quantity']) <= 1000 for row in forecasts)
    allocated = [row for row in forecasts if row['forecast_stage'] == 'allocated']
    assert sum(float(row['requested_quantity']) for row in allocated) == pytest.approx(1500)
    summary, = read(output / 'run_summary.csv')
    for key in ('truck_inventory_balance_error_max', 'trailer_inventory_balance_error_max',
                'reservation_overlap_min'):
        assert float(summary[key]) == pytest.approx(0, abs=1e-7)


def test_fixed_hydrogen_is_not_split_by_mobile_trailer_capacity(
        simulation_config, simulation_run, tmp_path):
    config = small_trailer_case(simulation_config, tmp_path)
    output = simulation_run('hydrogen_fixed', config, 'remote', parent=tmp_path)
    service, = read(output / 'energy_services.csv')
    assert service['provider_type'] == 'fixed_hydrogen'
    assert float(service['delivered_observed_quantity']) == pytest.approx(1500)
    assert not read(output / 'truck_missions.csv')
