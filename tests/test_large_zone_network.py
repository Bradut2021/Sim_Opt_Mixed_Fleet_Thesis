"""Test safety phase transitions and stand access on the airport layout."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import salabim as sim

from simopt_airport_operations.airport import Airport
from simopt_airport_operations.movement import SafetyCycle
from simopt_airport_operations.data_classes import AircraftInfo
from simopt_airport_operations.results import ResultRecorder
from simopt_airport_operations.service_roads import ServiceRoadUnavailableError


@pytest.mark.parametrize('source', ['A1','B1'])
@pytest.mark.parametrize('diameter', [40,41,49.99,50])
def test_live_large_zone_blocks_depot_link_and_terminal_h2_stands(
        simulation_config,project_root,source,diameter):
    sim.yieldless(True)
    env=sim.Environment(trace=False,random_seed=42,time_unit='minutes')
    env.seed=42
    env.energy_service_scenario='on-stand'
    env.service_modes={'hydrogen':'on-stand','electric':'on-stand'}
    env.gate_waiting_queue=sim.Queue(env=env)
    env.turnaround_config=simulation_config['turnaround']
    env.constraint_poll_interval=.1
    env.results=ResultRecorder(env,42,'on-stand')
    safety=deepcopy(simulation_config['safety_zones'])
    safety['hydrogen']['outer_diameter_m']=diameter
    book=str(project_root/'data/input/airport_h2_loop.xlsx')
    airport=env.airport=Airport(env,book,book,safety,simulation_config['airport_movement'])
    env.gates=airport.gates
    gates={gate.gate_id:gate for gate in airport.gates}
    h2=AircraftInfo('ZONE-H2',0,120,'Hydrogen','C','LH2',None,hydrogen_required_kg=100)
    saf=AircraftInfo('OTHER-SAF',0,120,'Conventional','C','SAF',None,saf_required_kg=100)

    for stand in ('C1','D1'):
        reasons=airport.static_gate_reasons(h2,gates[stand])
        assert ('hydrogen_terminal_clearance' in reasons) == (diameter>40)
        assert 'hydrogen_terminal_clearance' not in airport.static_gate_reasons(saf,gates[stand])
    env.service_modes['hydrogen']='remote'
    assert all('hydrogen_terminal_clearance' not in airport.static_gate_reasons(h2,gates[g])
               for g in ('C1','D1'))
    env.service_modes['hydrogen']='on-stand'

    def unexpected_wait(*args):
        pytest.fail('No existing traffic should need clearance in this empty airport')
    owner=SimpleNamespace(env=env,info=h2,result_key=1,assigned_gate=gates[source],
                          wait_for_constraint=unexpected_wait)
    cycle=SafetyCycle(airport,owner,'hydrogen',gates[source],diameter)

    def check_routes(closed):
        for stand in (g for g in airport.gates if g.assignable):
            for origin,target in (('PLATFORM_PARKING',stand.service_node),
                                  (stand.service_node,'PLATFORM_PARKING')):
                assert airport.truck_route(origin,target).nodes[-1]==target
        for origin,target in (('TRAILER_PARKING','GSE_A1'),('GSE_A1','TRAILER_PARKING')):
            if closed:
                with pytest.raises(ServiceRoadUnavailableError):
                    airport.truck_route(origin,target)
            else:
                assert airport.truck_route(origin,target).nodes[-1]==target

    closed = source == 'A1' and diameter >= 50
    cycle.set_phase('connection',diameter)
    assert cycle.active
    assert bool(cycle.service_edges)==closed
    assert not cycle.service_nodes
    check_routes(closed)
    event=env.results.zone_events[-1]
    assert event['active'] and event['diameter_m']==diameter
    assert bool(event['blocked_service_edges'])==closed

    cycle.set_phase('refueling',16)
    check_routes(False)
    cycle.set_phase('disconnection',diameter)
    check_routes(closed)
    cycle.release()
    check_routes(False)
