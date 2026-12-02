"""Test generated aircraft modes through the simulator and gate planner."""
from copy import deepcopy
import csv
import json

import pytest


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def test_generated_heart_and_elysian_pairs_and_a2_clearance(simulation_config,simulation_run):
    config=deepcopy(simulation_config)
    config['simulation']['duration_hours']=72
    config['remote_service']['fixed_charging_power_kw']={'A1':1000,'A3':1000}
    outputs={}
    for name,mode,scenario in [('heart_mobile','heart_only','on-stand'),('heart_fixed','heart_only','remote'),
                               ('elysian_fixed','elysian_fixed','remote'),('elysian_mobile','elysian_fixed','on-stand')]:
        current=deepcopy(config)
        current['schedule_generation']['aircraft_mode']=mode
        outputs[name]=simulation_run(name,current,scenario,use_adapter=True)
    manifests={name:json.loads((path/'demand/demand_manifest.json').read_text()) for name,path in outputs.items()}
    assert len({m['timetable_fingerprint'] for m in manifests.values()})==1
    assert len({m['base_demand_fingerprint'] for m in manifests.values()})==1
    assert manifests['heart_mobile']['demand_fingerprint']==manifests['heart_fixed']['demand_fingerprint']
    assert manifests['heart_mobile']['demand_fingerprint']==manifests['elysian_mobile']['demand_fingerprint']
    assert manifests['elysian_fixed']['demand_fingerprint']!=manifests['heart_fixed']['demand_fingerprint']
    aircraft={name:read(path/'aircraft_results.csv') for name,path in outputs.items()}
    for name,rows in aircraft.items():
        assert len(rows)==36 and all(r['completed']=='True' for r in rows)
        expected=2 if name=='elysian_fixed' else 0
        assert sum(r['aircraft_model']=='Elysian E9X' for r in rows)==expected
    e9x=[r for r in aircraft['elysian_fixed'] if r['aircraft_model']=='Elysian E9X']
    assert all(r['gate_id'] in ('A1','A3') for r in e9x)
    selected={r['aircraft_id'] for r in e9x}
    before={r['aircraft_id']:r for r in aircraft['heart_fixed']}
    for row in aircraft['elysian_fixed']:
        if row['aircraft_id'] not in selected:
            assert row['sampled_service_durations_json']==before[row['aircraft_id']]['sampled_service_durations_json']
    services=read(outputs['elysian_fixed']/'energy_services.csv')
    for service in services:
        if service['aircraft_id'] in selected:
            assert float(service['provider_power_kw'])==15000
            required = next(float(a['electric_required_kwh']) for a in e9x if a['aircraft_id']==service['aircraft_id'])
            assert 0 < required <= 11563.2 * .8
            assert float(service['delivered_observed_quantity'])==pytest.approx(required)
    presence=read(outputs['elysian_fixed']/'gate_presence.csv')
    e9x_keys={r['aircraft_key'] for r in e9x}
    for row in (r for r in presence if r['aircraft_key'] in e9x_keys):
        for buffer in (r for r in presence if r['gate_id']=='A2'):
            overlap=min(float(row['end_min']),float(buffer['end_min']))-max(float(row['start_min']),float(buffer['start_min']))
            assert overlap<=1e-8
    candidates=read(outputs['elysian_fixed']/'gate_plan_candidates.csv')
    protected=[r for r in candidates if r['gate_id']=='A2' and float(r['charger_preservation_indicator'])==1]
    assert protected and all(r['charger_preservation_reason']=='elysian_clearance_buffer' for r in protected)
    heart_candidates=read(outputs['heart_fixed']/'gate_plan_candidates.csv')
    assert all(float(r['charger_preservation_indicator'])==0 for r in heart_candidates if r['gate_id']=='A2')
