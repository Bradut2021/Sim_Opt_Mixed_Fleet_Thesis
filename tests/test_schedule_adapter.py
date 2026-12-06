"""Check the ground times used to generate the July schedule."""
from copy import deepcopy
import pytest

from simopt_airport_operations.schedule_adapter import generate


@pytest.fixture
def settings(simulation_config):
    return deepcopy(simulation_config['schedule_generation'])


@pytest.mark.parametrize('profile', ['baseline', 'higher'])
def test_departure_cutoff_preserves_july_source_ground_times(settings, profile):
    settings.update(source_date='2025-07-11', profile=profile)
    rows, audit, _, info = generate(settings, 42)
    shifted = info['retimed_retained']['RTM-021']
    assert shifted['source_departure'] == '21:55:00'
    assert shifted['shift_earlier_min'] == 56
    assert all(row['Departure Time'][:5] < '21:00' for row in rows)
    for visit in audit:
        if visit['flight_id'] == 'RTM-021':
            assert visit['scheduled_ground_min'] == 135
        if visit['source_market'] == 'growth':
            assert visit['scheduled_ground_min'] == (65 if visit['aircraft_type']=='Hydrogen' else 45)
