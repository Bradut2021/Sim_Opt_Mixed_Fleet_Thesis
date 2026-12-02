"""Apply a fixed-only E9X substitution to an already generated Heart timetable."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math

from .data_classes import ELYSIAN_E9X
from .results import keyed_rng
from .temporal_demand import temporal_audit

AIRCRAFT_MODES = ('heart_only', 'elysian_fixed')


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def timetable_fingerprint(rows):
    fields=('Aircraft Registration','Arrival Time','Departure Time','Inbound Airport','Outbound Airport')
    return fingerprint([{field:row[field] for field in fields} for row in rows])


def apply_deployment(base, base_audit, base_info, settings, seed, electric_mode, parameters=None):
    """Replace eligible Heart visits with E9X visits on fixed infrastructure."""
    mode=settings.get('aircraft_mode','heart_only')
    if mode not in AIRCRAFT_MODES:
        raise ValueError(f'schedule_generation.aircraft_mode must be one of {AIRCRAFT_MODES}')
    requested=settings.get('elysian_flights',2)
    if isinstance(requested,bool) or not isinstance(requested,int) or requested not in (1,2):
        raise ValueError('schedule_generation.elysian_flights must be 1 or 2')
    limit=float(settings.get('elysian_study_range_km',750))
    if not math.isfinite(limit) or limit<=0:
        raise ValueError('elysian_study_range_km must be finite and positive')
    if electric_mode not in ('on-stand','remote'):
        raise ValueError('Electric service must be on-stand or remote')
    rows,audit,info=deepcopy(base),deepcopy(base_audit),deepcopy(base_info)
    original={row['Aircraft Registration']:row for row in base}
    reference_range = float((parameters or {}).get('electric_range_km', 750))
    if not math.isfinite(reference_range) or reference_range <= 0:
        raise ValueError('E9X electric range must be finite and positive')
    limit = min(limit, reference_range)
    candidates=[row for row in audit if row['aircraft_key'] in ('HEART-E','HEART-H')
                and max(row['inbound_km'],row['outbound_km'])<=limit]
    # Rank eligible visits by distance and spread substitutions across clock periods.
    candidates.sort(key=lambda row:(-max(row['inbound_km'],row['outbound_km']),
        keyed_rng(seed,'elysian_slot',row['flight_id']).random()))
    size=info['temporal_balance']['period_minutes']
    def period(row):
        clock=original[row['flight_id']]['Arrival Time']
        return (60*int(clock[:2])+int(clock[3:5]))//size
    selected=[]
    while candidates and len(selected)<requested:
        unused=[row for row in candidates if period(row) not in {period(r) for r in selected}]
        chosen=(unused or candidates)[0]
        selected.append(chosen)
        candidates.remove(chosen)
    selected_ids=[row['flight_id'] for row in selected]
    applied=mode=='elysian_fixed' and electric_mode=='remote'
    if applied and len(selected_ids)!=requested:
        raise ValueError(f'Requested {requested} E9X visits, but only {len(selected_ids)} Heart missions '
                         'pass both-leg range screening; change the count or mission pool')
    for row in audit:
        row.update(base_aircraft_key=row['aircraft_key'],
                   base_aircraft_type=row['aircraft_type'],
                   base_aircraft_model=original[row['flight_id']]['Aircraft Model'],
                   deployment_changed=False)
    if applied:
        if not isinstance(parameters,dict):
            raise ValueError('elysian_e9x parameters are required for fixed E9X deployment')
        capacity = float(parameters['battery_capacity_kwh'])
        minimum = float(parameters.get('minimum_soc_pct', 5))
        target = float(parameters['departure_soc_pct'])
        if not math.isfinite(capacity) or capacity <= 0 or not 0 <= minimum < target <= 100:
            raise ValueError('Invalid E9X battery capacity or operating SOC window')
        usable = capacity * (target - minimum) / 100
        by_id={row['Aircraft Registration']:row for row in rows}
        by_audit={row['flight_id']:row for row in audit}
        for flight_id in selected_ids:
            row=by_id[flight_id]
            leg = by_audit[flight_id]['outbound_km']
            uplift = usable * leg / reference_range
            departure = minimum + 100 * uplift / capacity
            row.update({'Aircraft Type':'Electric','Aircraft Model':ELYSIAN_E9X,'Aircraft Code':'C',
                'SAF Required kg':0,'Hydrogen Required kg':0,'Electric Required kWh':uplift,
                'Battery Capacity kWh':capacity,'Arrival SoC %':minimum,
                'Calculated Target SoC %':departure,'Max Charging C-rate':''})
            by_audit[flight_id].update(aircraft_key='ELYSIAN-E9X',aircraft_type='Electric',
                study_seats=parameters.get('seats',90),saf_uplift_kg=0,hydrogen_uplift_kg=0,charge_kwh=uplift,
                arrival_soc_pct=minimum,target_soc_pct=departure,electric_leg_km=leg,saf_leg_km=0,
                proxy_planning_ground_min='',deployment_changed=True)
    counts=dict(Counter(row['Aircraft Type'] for row in rows))
    info.update(aircraft_mode=mode,base_demand_fingerprint=base_info['demand_fingerprint'],
        timetable_fingerprint=timetable_fingerprint(rows),demand_fingerprint=fingerprint(rows),
        counts=counts,achieved_shares={kind:counts.get(kind,0)/len(rows) for kind in
            ('Conventional','Hydrogen','Electric','Hybrid-electric')},
        elysian_deployment=dict(requested_count=requested,applied=applied,
            count=len(selected_ids) if applied else 0,candidate_slots=selected_ids,
            aircraft_ids=selected_ids if applied else [],electric_service=electric_mode,
            study_range_km=limit,energy_model='Arrives at minimum SOC and charges for the outbound distance at usable energy per unit range',
            selection='Longest feasible Heart missions, preferring distinct clock periods'))
    if applied:
        info['base_temporal_balance']=deepcopy(info['temporal_balance'])
        observed=temporal_audit(rows,size)
        for before,after in zip(info['temporal_balance']['periods'],observed):
            for key in ('conventional','hydrogen','electric','hybrid','hydrogen_share','electric_based_share'):
                before[key]=after[key]
        info['temporal_balance']['expectation_reference']='Heart-only base schedule'
    return rows,audit,info
