"""Test generated demand through the CLI and energy service."""
import csv
import json

import pytest


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def test_generated_demand_paired_and_all_fuel_overheads_fixed(simulation_config,simulation_run):
    config=simulation_config
    config['simulation']['duration_hours']=72
    outputs=[]
    for scenario,seed in (('on-stand',42),('remote',42),('on-stand',43)):
        outputs.append(simulation_run(f'generated_{scenario}_{seed}',config,scenario,
                       seed=seed,use_adapter=True))
    manifests=[json.loads((p/'demand/demand_manifest.json').read_text()) for p in outputs]
    assert manifests[0]['demand_fingerprint']==manifests[1]['demand_fingerprint']
    assert manifests[0]['demand_fingerprint']!=manifests[2]['demand_fingerprint']
    assert read(outputs[0]/'demand/temporal_fleet_distribution.csv') == read(
        outputs[1]/'demand/temporal_fleet_distribution.csv')
    inputs=[]
    for output in outputs:
        rows=read(output/'aircraft_results.csv')
        assert len(rows)==36 and all(r['completed']=='True' for r in rows)
        inputs.append({r['aircraft_id']:json.loads(r['sampled_service_durations_json']) for r in rows})
        for row in rows:
            if row['aircraft_type']=='Hydrogen':
                values=json.loads(row['sampled_service_durations_json'])
                assert sum(v for k,v in values.items() if k.startswith('hydrogen_phase_'))==9
        summary=read(output/'run_summary.csv')[0]
        assert float(summary['reservation_overlap_min'])==pytest.approx(0)
        assert float(summary['truck_inventory_balance_error_max'])==pytest.approx(0)
        assert float(summary['trailer_inventory_balance_error_max'])==pytest.approx(0)
        for carrier in ('saf','hydrogen','electric'):
            suffix='kwh' if carrier=='electric' else 'kg'
            assert float(summary[f'{carrier}_required_{suffix}'])==pytest.approx(float(summary[f'{carrier}_delivered_{suffix}']))
    assert inputs[0]==inputs[1]
