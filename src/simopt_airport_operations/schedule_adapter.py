"""Create a reproducible future day from scheduled movements and mission screens."""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from openpyxl import load_workbook

from .results import keyed_rng
from .e9x_deployment import apply_deployment
from .mission_energy import (
    hydrogen_mass_kg, reference_mission_fuel_kg, hybrid_battery_uplift_kwh,
)
from .temporal_demand import balanced_matching, growth_periods, period_minutes, temporal_audit
from .utils import resolve_input_file

KINDS = ('Conventional', 'Hydrogen', 'Electric', 'Hybrid-electric')
CARRIERS = {'Hydrogen': 'hydrogen', 'Electric': 'electric', 'Hybrid-electric': 'hybrid'}
ADAPTER_VERSION = 'scheduled_missions_v9_rtm_missions'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    """Write a run's demand records to CSV."""
    rows = list(rows)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['status'])
        writer.writeheader()
        writer.writerows(rows)


def source_datetime(value, swap_excel_dates=False):
    """Parse day-first dates and correct transposed workbook dates."""
    if isinstance(value, datetime):
        # Swap the day and month on workbook dates converted by Excel.
        if swap_excel_dates:
            if value.day > 12:
                raise ValueError("Excel date cannot be day/month swapped; check source format")
            value = value.replace(month=value.day, day=value.month)
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing scheduled timestamp: {value!r}")
    text = value.strip()
    if "/" in text:
        text = re.sub(r"(\.\d{6})\d+", r"\1", text)
        for fmt in ("%d/%m/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        raise ValueError(f"Invalid day-first scheduled timestamp: {value!r}")
    return datetime.fromisoformat(text)


def normal_name(value):
    text = unicodedata.normalize('NFKD', str(value or '')).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]', '', text.lower())


def table_file(settings, key):
    return resolve_input_file(settings[key]).resolve()


@lru_cache(maxsize=8)
def _source_records(path, sheet, swap_dates, mtime_ns):
    """Cache the source movements used to prepare schedules."""
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        iterator = book[sheet].values
        headers = next(iterator)
        required = {'AircraftRegistration', 'TrafficType', 'ScheduledLocal', 'Airport',
                    'AircraftDescription', 'FlightNumber'}
        if not required <= set(headers):
            raise ValueError(f'Movement workbook is missing {sorted(required-set(headers))}')
        rows = []
        for index, values in enumerate(iterator, 2):
            if not any(v is not None for v in values):
                continue
            row = dict(zip(headers, values))
            try:
                scheduled = source_datetime(row['ScheduledLocal'], swap_dates)
            except ValueError as error:
                raise ValueError(f'Movement row {index}: {error}') from error
            rows.append(dict(row, source_row=index, scheduled=scheduled))
        return tuple(rows)
    finally:
        book.close()


def airport_code(movement, aliases):
    name = movement['Airport']
    try:
        return aliases[normal_name(name)]
    except KeyError:
        raise ValueError(f"Movement row {movement['source_row']}: add coordinates or an alias for {name!r} to mission_destinations.csv") from None


def source_visits(settings, catalogue=None):
    """Pair consecutive arrival/departure movements of the same registration."""
    path = table_file(settings, 'source_workbook')
    records = _source_records(str(path), settings['source_sheet'],
        settings.get('swap_excel_datetime_day_month', False), path.stat().st_mtime_ns)
    day = datetime.fromisoformat(settings['source_date']).date()
    policy = settings.get('retained_proxy_rule', 'listed_types')
    if policy not in ('listed_types', 'distance_for_unlisted'):
        raise ValueError(f'Unknown retained_proxy_rule: {policy}')
    if policy != 'listed_types':
        _, routes, aliases = catalogue if catalogue is not None else load_catalogue(settings)
        cutoff = float(settings['regional_proxy_limit_km'])
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError('regional_proxy_limit_km must be finite and positive')
    excluded_patterns = tuple(p.casefold() for p in settings.get('rotorcraft_patterns', []))
    def is_rotorcraft(row):
        return any(p in str(row['AircraftDescription']).casefold() for p in excluded_patterns)
    rules = settings['existing_aircraft_rules']
    def rule(row):
        return next((r for r in rules if r['pattern'].casefold() in
                     str(row['AircraftDescription']).casefold()), None)
    unique, duplicates = {}, []
    for row in records:
        key = (row['AircraftRegistration'], row['TrafficType'], row['scheduled'],
               row['FlightNumber'], row['Airport'])
        if key in unique:
            duplicates.append(row)
        else:
            unique[key] = row
    annual = [r for r in unique.values() if not is_rotorcraft(r) and (policy != 'listed_types' or rule(r) is not None)]
    selected = [r for r in unique.values() if r['scheduled'].date() == day]
    commercial = [r for r in annual if r['scheduled'].date() == day]
    by_tail = defaultdict(list)
    for row in unique.values():
        if not row['AircraftRegistration']:
            raise ValueError(f'Movement row {row["source_row"]}: missing registration')
        if row['TrafficType'] not in ('A', 'D'):
            raise ValueError(f'Unsupported movement direction on row {row["source_row"]}')
        by_tail[str(row['AircraftRegistration'])].append(row)
    visits, paired = [], set()
    for tail, movements in sorted(by_tail.items()):
        movements.sort(key=lambda r: (r['scheduled'], r['source_row']))
        for arrival, departure in zip(movements, movements[1:]):
            if arrival['TrafficType'] != 'A' or departure['TrafficType'] != 'D':
                continue
            if arrival['scheduled'].date() != day or departure['scheduled'].date() != day:
                continue
            a_rule, d_rule = rule(arrival), rule(departure)
            if is_rotorcraft(arrival) or is_rotorcraft(departure):
                continue
            if departure['scheduled'] <= arrival['scheduled']:
                continue
            if policy == 'listed_types' and (a_rule is None or d_rule is None):
                continue
            if a_rule and d_rule and a_rule != d_rule:
                raise ValueError(f'Conflicting known profiles for {tail} at rows {arrival["source_row"]} and {departure["source_row"]}')
            matched_rule = a_rule or d_rule
            by_distance = matched_rule is None
            if by_distance:
                if not any(row['AircraftDescription'] for row in (arrival, departure)):
                    raise ValueError(f'Missing aircraft description for {tail}; cannot determine fixed-wing eligibility')
                longest_leg = max(routes[airport_code(row, aliases)]['distance_km'] for row in (arrival, departure))
                market = 'regional' if longest_leg <= cutoff else 'single_aisle'
                key = settings['distance_proxy_keys'][market]
            else:
                key, market = matched_rule['key'], matched_rule['market']
            paired.update((arrival['source_row'], departure['source_row']))
            visits.append(dict(tail=tail, arrival=arrival, departure=departure,
                               source_key=key, market=market, distance_proxy=by_distance))
    visits.sort(key=lambda r: (r['arrival']['scheduled'], r['tail']))
    if not visits:
        raise ValueError(f'No eligible same-day scheduled turns on {day}')
    excluded = [dict(source_row=r['source_row'], registration=r['AircraftRegistration'],
        direction=r['TrafficType'], scheduled=r['scheduled'].isoformat(), airport=r['Airport'],
        aircraft=r['AircraftDescription'], reason='rotorcraft' if is_rotorcraft(r) else 'unsupported aircraft class' if policy=='listed_types' and rule(r) is None
        else 'overnight boundary or unpaired movement') for r in selected if r['source_row'] not in paired]
    excluded += [dict(source_row=r['source_row'], registration=r['AircraftRegistration'],
        direction=r['TrafficType'], scheduled=r['scheduled'].isoformat(), airport=r['Airport'],
        aircraft=r['AircraftDescription'], reason='duplicate movement') for r in duplicates
        if r['scheduled'].date() == day]
    info = dict(source_date=day.isoformat(), source_movements=len(selected),
        supported_day_movements=len(commercial), supported_annual_movements=len(annual),
        paired_retained_turns=len(visits), excluded_movements=len(excluded),
        excel_date_swap=settings.get('swap_excel_datetime_day_month', False))
    return visits, excluded, info


def load_catalogue(settings):
    """Load aircraft proxies and destination data for mission screening."""
    aircraft = {}
    for source in read_csv(table_file(settings, 'aircraft_profiles_file')):
        aircraft[source['Key']] = {key: (value if key in ('Key','Aircraft proxy','Service mode','Code letter','Hydrogen propulsion')
            else float(value)) for key, value in source.items()}
        profile = aircraft[source['Key']]
        if (profile['Service mode'] == 'Hydrogen'
                and profile.get('Hydrogen propulsion') not in ('combustion', 'fuel_cell')):
            raise ValueError(f"Explicit hydrogen propulsion required for {source['Key']}")
    routes = {r['iata']: r for r in read_csv(table_file(settings, 'destinations_file'))}
    base = routes['RTM']
    for route in routes.values():
        lat1, lat2 = map(math.radians, (float(base['latitude']), float(route['latitude'])))
        dlat = lat2-lat1
        dlon = math.radians(float(route['longitude'])-float(base['longitude']))
        h = math.sin(dlat/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        route['distance_km'] = 2*6371*math.asin(math.sqrt(min(1., h)))*settings['route_distance_multiplier']
    aliases = {}
    for iata, route in routes.items():
        for name in (iata, route['icao'], route['airport'], *route['aliases'].split(';')):
            if name:
                key = normal_name(name)
                if key in aliases and aliases[key] != iata:
                    raise ValueError(f'Ambiguous airport alias {name!r}')
                aliases[key] = iata
    return aircraft, routes, aliases


def mission_fields(key, inbound, outbound, aircraft, routes, settings):
    """Check both route legs and calculate the outbound uplift."""
    a = aircraft[key]
    distances = [routes[code]['distance_km'] for code in (inbound, outbound)]
    if max(distances) > a['Study limit km'] + 1e-9:
        raise ValueError('route exceeds aircraft study range')
    limits = settings['mobile_service_capacity']
    results = []
    for distance in distances:
        row = {'Aircraft Type': a['Service mode'], 'Aircraft Model': a['Aircraft proxy'],
            'Aircraft Code': a['Code letter'], 'SAF Required kg': 0, 'Hydrogen Required kg': 0,
            'Electric Required kWh': 0, 'Battery Capacity kWh': '', 'Arrival SoC %': '',
            'Calculated Target SoC %': '', 'Max Charging C-rate': ''}
        if a['Service mode'] in ('Conventional','Hydrogen'):
            equiv = reference_mission_fuel_kg(
                distance, a['Speed km/h'], a['Taxi kg/min'], a['Air kg/min'],
                settings['total_taxi_allowance_min'], settings['airborne_fixed_allowance_min'],
                settings['mission_consumption_multiplier'])
            h2 = a['Service mode'] == 'Hydrogen'
            if h2:
                quantity = hydrogen_mass_kg(equiv, settings['saf_lhv_mj_per_kg'],
                    settings['hydrogen_lhv_mj_per_kg'], propulsion=a['Hydrogen propulsion'],
                    conventional_spfc=a['Conventional SPFC kg/J'],
                    fuel_cell_spfc=a['Fuel-cell SPFC kg/J'])
            else:
                quantity = math.ceil(equiv * a['SAF factor'])
            if quantity+a['Reserve kg'] > a['Tank screen kg']:
                raise ValueError('mission uplift plus reserve exceeds tank screen')
            if not h2 and quantity > limits['saf_kg']:
                raise ValueError('mission uplift exceeds single mobile provider capacity')
            row['Hydrogen Required kg' if h2 else 'SAF Required kg'] = quantity
        else:
            bus = (a['Fixed kWh']+a['kWh/km']*distance)*settings['mission_consumption_multiplier']
            if a['Service mode'] == 'Hybrid-electric':
                electricity = hybrid_battery_uplift_kwh(
                    distance, a['Electric range km'], a['Battery kWh'],
                    a['Min SoC'], a['Max SoC'], a['Fixed kWh'], a['kWh/km'],
                    settings['mission_consumption_multiplier'])
                fuel_distance = max(0.0, distance-a['Electric range km'])
                cruise_fuel = reference_mission_fuel_kg(
                    fuel_distance, a['Speed km/h'], taxi_kg_per_min=0,
                    air_kg_per_min=a['Air kg/min'], taxi_allowance_min=0,
                    airborne_allowance_min=0,
                    consumption_multiplier=settings['mission_consumption_multiplier'])
                fuel = math.ceil(cruise_fuel * a['SAF factor'])
            else:
                electricity, fuel = math.ceil(bus), 0
            arrival = 100*a['Min SoC']
            target = arrival + 100*electricity/a['Battery kWh']
            if target > 100*a['Max SoC']+1e-9 or electricity > limits['electric_kwh']:
                raise ValueError('mission exceeds usable battery or one mobile battery supply')
            if fuel+a['Reserve kg'] > a['Tank screen kg'] or fuel > limits['saf_kg']:
                raise ValueError('hybrid fuel demand exceeds tank or mobile provider capacity')
            row.update({'SAF Required kg': fuel, 'Electric Required kWh': electricity,
                'Battery Capacity kWh': a['Battery kWh'], 'Arrival SoC %': arrival,
                'Calculated Target SoC %': target, 'Max Charging C-rate': a['Charge C-rate']})
        results.append(row)
    return results[-1]  # Use the outbound leg to calculate uplift.


def rounded_counts(total, shares):
    """Allocate whole visits by largest remainders, retaining the total exactly."""
    if any(not math.isfinite(v) or v < 0 for v in shares.values()) or not math.isclose(sum(shares.values()),1):
        raise ValueError('Fleet shares must be finite, nonnegative and sum to one')
    raw = {k: total*v for k,v in shares.items()}
    counts = {k: math.floor(v+1e-12) for k,v in raw.items()}
    for key in sorted(raw, key=lambda k: (-(raw[k]-counts[k]), k))[:total-sum(counts.values())]:
        counts[key] += 1
    return counts


def minutes(text):
    value = datetime.strptime(text, '%H:%M')
    return value.hour*60+value.minute


def clock(value):
    return f'{value//60:02d}:{value%60:02d}'


def feasible_matching(slots, tokens, seed):
    """Balance timed visits over the day while meeting every quota exactly."""
    if any('time_period' not in slot for slot in slots):
        raise ValueError('Every generated visit needs a time period')
    return balanced_matching(slots, tokens, seed)


def _generate_heart(settings, seed):
    """Generate the seeded Heart timetable and fleet assignments."""
    settings = deepcopy(settings)
    aircraft, routes, aliases = load_catalogue(settings)
    visits, excluded, source_info = source_visits(settings, (aircraft, routes, aliases))
    size = period_minutes(settings)
    fraction = Decimal(str(settings['turnaround_growth_fraction']))
    if not fraction.is_finite() or fraction < 0:
        raise ValueError('turnaround_growth_fraction must be finite and nonnegative')
    extra = int((len(visits) * fraction).to_integral_value(rounding=ROUND_HALF_UP))
    growth = dict(adapter_version=('scheduled_missions_v10_fixed_wing' if settings.get('retained_proxy_rule') == 'distance_for_unlisted' else ADAPTER_VERSION),
                  turnaround_growth_fraction=float(fraction),
                  realised_turnaround_growth_fraction=extra / len(visits) if visits else None,
                  growth_rule='Growth applies to retained turnaround pairs, rounded to the nearest whole visit with halves up')
    cutoff = minutes(settings['scheduled_departure_cutoff']) if 'scheduled_departure_cutoff' in settings else 1440
    spacing = float(settings['minimum_added_movement_spacing_min'])
    if not math.isfinite(spacing) or spacing < 0:
        raise ValueError('Movement spacing must be finite and nonnegative')
    retained_movements = [
        minutes(visit[direction]['scheduled'].strftime('%H:%M'))
        for visit in visits if minutes(visit['departure']['scheduled'].strftime('%H:%M')) < cutoff
        for direction in ('arrival', 'departure')
    ]
    retimed = {}
    slots, audit = [], []
    for index, visit in enumerate(visits, 1):
        row = {'Aircraft Registration': f'RTM-{index:03d}',
            'Arrival Time': visit['arrival']['scheduled'].strftime('%H:%M:%S'),
            'Departure Time': visit['departure']['scheduled'].strftime('%H:%M:%S'),
            'Traffic Group': 'Retained traffic', 'Study Tail': f'STUDY-{index:03d}',
            'Source Registration': visit['tail'], 'Source Arrival Row': visit['arrival']['source_row'],
            'Source Departure Row': visit['departure']['source_row'], 'Source Market': visit['market']}
        original_departure = minutes(row['Departure Time'][:5])
        if original_departure >= cutoff:
            original_arrival = minutes(row['Arrival Time'][:5])
            duration = original_departure - original_arrival
            departure = next((t for t in range(cutoff - 1, duration - 1, -1)
                              if all(abs(t - m) >= spacing and abs(t - duration - m) >= spacing
                                     for m in retained_movements)), None)
            if departure is None:
                raise ValueError(f"No earlier slot preserves the duration of {row['Aircraft Registration']}")
            retimed[row['Aircraft Registration']] = dict(source_arrival=row['Arrival Time'],
                source_departure=row['Departure Time'], shift_earlier_min=original_departure - departure)
            row['Arrival Time'] = clock(departure - duration) + row['Arrival Time'][5:]
            row['Departure Time'] = clock(departure) + row['Departure Time'][5:]
            retained_movements.extend((departure - duration, departure))
        codes = [airport_code(visit[direction], aliases) for direction in ('arrival','departure')]
        row['Inbound Airport'], row['Outbound Airport'] = codes
        choices = {}
        for kind, key in [('Conventional', visit['source_key']),
                          ('Hydrogen', settings['hydrogen_replacement_key'][visit['market']]),
                          ('Electric','HEART-E'), ('Hybrid-electric','HEART-H')]:
            if (settings['profile'] == 'higher' and kind == 'Electric' and not visit['distance_proxy']):
                continue
            if not settings['allow_seat_capacity_reduction'] and aircraft[key]['Seats'] < aircraft[visit['source_key']]['Seats']:
                continue
            try:
                choices[kind] = (key, mission_fields(key,*codes,aircraft,routes,settings))
            except ValueError:
                continue
        if 'Conventional' not in choices:
            raise ValueError(f'Original mission {row["Aircraft Registration"]} fails its fuel/tank screen: {codes}')
        slots.append(dict(row=row, choices=choices, market=visit['market'], source_key=visit['source_key'],
                          source_description=visit['arrival']['AircraftDescription'], distance_proxy=visit['distance_proxy'],
                          time_period=minutes(row['Arrival Time'][:5])//size))
    growth_options = {}
    for kind, carrier in CARRIERS.items():
        key = settings['growth_aircraft_key'][carrier]
        options = []
        for destination in settings['growth_destination_pool'][carrier]:
            if destination not in routes:
                raise ValueError(f'Unknown growth destination {destination}')
            try:
                fields = mission_fields(key,destination,destination,aircraft,routes,settings)
                options.append((destination,key,fields))
            except ValueError:
                continue
        growth_options[kind] = options
    start, end = map(minutes, settings['growth_window'])
    spacing = float(settings['minimum_added_movement_spacing_min'])
    if start >= end or not math.isfinite(spacing) or spacing < 0:
        raise ValueError('Growth window must be ordered and movement spacing finite and nonnegative')
    end = min(end - 1, cutoff - 1)
    durations = settings['growth_ground_time_min']
    if any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in durations.values()):
        raise ValueError('Growth ground windows must be positive whole minutes')
    periods = growth_periods(slots, extra, settings, start, end, list(durations.values()))
    for index, (period, rank, period_count) in enumerate(periods, 1):
        row = {'Aircraft Registration': f'NEW-{index:03d}', 'Arrival Time': '', 'Departure Time': '',
            'Traffic Group': 'Added traffic', 'Study Tail': f'NEW-{index:03d}',
            'Source Registration': '', 'Source Arrival Row': '', 'Source Departure Row': '',
            'Source Market': 'growth', 'Inbound Airport': '', 'Outbound Airport': ''}
        choices = {kind: True for kind, options in growth_options.items() if options
                   and max(start,period*size) <= min(end-durations[CARRIERS[kind]],(period+1)*size-1)}
        slots.append(dict(row=row, choices=choices, market='growth', source_key='',
                          time_period=period,time_rank=rank,period_added_count=period_count))
    # Match fleet quotas across eligible clock periods.
    tokens, target_info = target_tokens(settings, slots, extra)
    try:
        if settings['profile']=='baseline':
            # Vary the electric/hybrid split while preserving the combined quota.
            original_counts=Counter(k for k,m in tokens)
            combined=original_counts['Electric']+original_counts['Hybrid-electric']
            preferred=original_counts['Electric']
            splits=sorted(range(combined+1),key=lambda n:(
                combined>=2 and n in (0,combined),abs(n-preferred),n))
            assignments=None
            for battery in splits:
                candidate=[(k,None) for k in ('Conventional','Hydrogen')
                           for _ in range(original_counts[k])]
                candidate += [('Electric',None)]*battery+[('Hybrid-electric',None)]*(combined-battery)
                try:
                    assignments=feasible_matching(slots,candidate,seed)
                except ValueError:
                    continue
                tokens=candidate
                target_info['counts']=dict(Counter(k for k,m in tokens))
                break
            if assignments is None:
                raise ValueError('No feasible battery/hybrid split')
        else:
            assignments = feasible_matching(slots,tokens,seed)
    except ValueError as error:
        feasible = {kind: sum(kind in slot['choices'] for slot in slots) for kind in KINDS}
        raise ValueError(f'Fleet target cannot be met with unchanged existing routes and green-only growth. '
            f'Targets: {dict(Counter(k for k,m in tokens))}; {extra} new turns; '
            f'feasible visit counts: {feasible}. Change fleet shares, growth or the destination pool.') from error
    existing_movements = [minutes(slot['row'][field][:5]) for slot in slots if slot['market']!='growth'
                          for field in ('Arrival Time','Departure Time')]
    occupied = existing_movements[:]
    for i,j in assignments:
        slot, kind = slots[i], tokens[j][0]
        row = slot['row']
        if slot['market']=='growth':
            destination,key,fields = keyed_rng(seed,'growth_destination',row['Aircraft Registration'],kind).choice(growth_options[kind])
            row['Inbound Airport'] = row['Outbound Airport'] = destination
            duration = settings['growth_ground_time_min'][CARRIERS[kind]]
            if isinstance(duration,bool) or not isinstance(duration,int) or duration<=0:
                raise ValueError('Growth ground windows must be positive whole minutes')
            lower=max(start,slot['time_period']*size)
            upper=min(end-duration,(slot['time_period']+1)*size-1)
            candidates = [t for t in range(lower,upper+1)
                          if all(abs(t-m)>=spacing and abs(t+duration-m)>=spacing for m in occupied)]
            if not candidates:
                raise ValueError('No free growth timetable slots; relax spacing, growth or window')
            rng=keyed_rng(seed,'growth_time',row['Aircraft Registration'],kind)
            fraction=(slot['time_rank']+.375+.25*rng.random())/slot['period_added_count']
            preferred=lower+(upper-lower)*fraction
            arrival=min(candidates,key=lambda value:abs(value-preferred))
            row['Arrival Time'],row['Departure Time'] = clock(arrival),clock(arrival+duration)
            occupied.extend((arrival,arrival+duration))
        else:
            key, fields = slot['choices'][kind]
        row.update(fields)
        a = aircraft[key]
        audit.append(dict(flight_id=row['Aircraft Registration'], source_registration=row['Source Registration'],
            traffic_group=row['Traffic Group'], source_market=slot['market'], aircraft_key=key,
            source_description=slot.get('source_description',''), distance_proxy=slot.get('distance_proxy',False),
            aircraft_type=kind, source_aircraft_key=slot['source_key'],
            source_seats=aircraft[slot['source_key']]['Seats'] if slot['source_key'] and not slot['distance_proxy'] else '', study_seats=a['Seats'],
            inbound=row['Inbound Airport'],outbound=row['Outbound Airport'],
            inbound_km=routes[row['Inbound Airport']]['distance_km'],outbound_km=routes[row['Outbound Airport']]['distance_km'],
            electric_leg_km=(min(routes[row['Outbound Airport']]['distance_km'], a['Electric range km'])
                             if kind=='Hybrid-electric' else ''),
            saf_leg_km=(max(0.0, routes[row['Outbound Airport']]['distance_km']-a['Electric range km'])
                       if kind=='Hybrid-electric' else ''),
            scheduled_ground_min=minutes(row['Departure Time'][:5])-minutes(row['Arrival Time'][:5]),
            proxy_planning_ground_min=a['Minimum ground min'],
            saf_uplift_kg=row['SAF Required kg'],hydrogen_uplift_kg=row['Hydrogen Required kg'],
            charge_kwh=row['Electric Required kWh'],arrival_soc_pct=row['Arrival SoC %'],
            target_soc_pct=row['Calculated Target SoC %']))
    schedule = sorted((s['row'] for s in slots), key=lambda r:(r['Arrival Time'],r['Aircraft Registration']))
    counts = dict(Counter(r['Aircraft Type'] for r in schedule))
    canonical = json.dumps(schedule,sort_keys=True,separators=(',',':')).encode()
    info = dict(**growth,seed=int(seed),profile=settings['profile'],**source_info,
        hybrid_mission_rule='Electric range first; electric taxi, take-off and landing; SAF for remaining cruise distance only; arrive at minimum SOC and charge for the outbound electric leg',
        additional_turns=extra,total_turns=len(schedule),counts=counts,retimed_retained=retimed,
        achieved_shares={k:counts.get(k,0)/len(schedule) for k in KINDS},targets=target_info,
        demand_fingerprint=hashlib.sha256(canonical).hexdigest(),
        temporal_balance=dict(period_minutes=size,periods=temporal_audit(schedule,size,slots,tokens),
            rule='Minimise proportional carrier-quota error by period within the relevant source market; mission feasibility is mandatory'),
        scope='Consecutive same-day pairs, with retained proxy rule ' + settings.get('retained_proxy_rule','listed_types'),
        route_rule='Retain source routes and ground durations; shift late pairs earlier to meet the departure cutoff',
        seat_rule='Replacement visit demand assumed to fit proxy seats' if settings['allow_seat_capacity_reduction'] else 'No seat reduction permitted')
    return schedule,audit,excluded,info


def target_tokens(settings, slots, extra):
    """Define baseline total-fleet quotas or retained-market higher-share quotas."""
    if settings['profile']=='higher':
        higher=settings['higher_share']
        if any(not math.isfinite(float(v)) or not 0<=float(v)<=1 for v in higher.values()):
            raise ValueError('Higher market shares and growth battery fraction must lie in [0,1]')
        singles=sum(s['market']=='single_aisle' for s in slots)
        regional=sum(s['market']=='regional' for s in slots)
        hydrogen=math.floor(singles*higher['single_aisle_hydrogen_share']+1e-12)
        regional_green=math.floor(regional*higher['regional_electric_based_share']+1e-12)
        growth_h2=math.floor(extra*float(higher.get('growth_hydrogen_fraction',0))+.5)
        battery=math.floor((extra-growth_h2)*higher['growth_battery_fraction']+.5)
        tokens=[('Hydrogen','single_aisle')]*hydrogen+[('Conventional','single_aisle')]*(singles-hydrogen)
        regional_battery = 0
        if settings.get('retained_proxy_rule', 'listed_types') != 'listed_types':
            eligible_battery = sum(slot['market']=='regional' and 'Electric' in slot['choices'] for slot in slots)
            regional_battery = min(eligible_battery, regional_green)
        tokens += [('Electric','regional')]*regional_battery
        tokens += [('Hybrid-electric','regional')]*(regional_green-regional_battery)+[('Conventional','regional')]*(regional-regional_green)
        tokens += [('Hydrogen','growth')]*growth_h2+[('Electric','growth')]*battery
        tokens += [('Hybrid-electric','growth')]*(extra-growth_h2-battery)
        return tokens,dict(rule='Retained market upper shares before separate green growth; floor retained counts',
            regional_denominator=regional,regional_selected=regional_green,single_aisle_denominator=singles,
            single_aisle_h2=hydrogen,growth_hydrogen=growth_h2,growth_electric=battery,
            growth_hybrid=extra-growth_h2-battery,**higher)
    if settings['profile']!='baseline':
        raise ValueError('schedule_generation.profile must be baseline or higher')
    shares=settings['fleet_shares']
    h2=float(shares['hydrogen'])
    electric_based=float(shares['electric_based'])
    grouped=rounded_counts(len(slots),dict(Conventional=1-h2-electric_based,Hydrogen=h2,ElectricBased=electric_based))
    combined=grouped.pop('ElectricBased')
    preference=float(settings['battery_fraction_within_electric_based'])
    if not 0<=preference<=1:
        raise ValueError('battery_fraction_within_electric_based must lie in [0,1]')
    feasible_e=sum('Electric' in s['choices'] for s in slots)
    feasible_h=sum('Hybrid-electric' in s['choices'] for s in slots)
    low=max(0,combined-feasible_h)
    high=min(combined,feasible_e)
    if combined>=2 and low<=high and feasible_e and feasible_h:
        low=max(1,low); high=min(combined-1,high)
    if low>high:
        raise ValueError('Combined electric/hybrid target has insufficient feasible missions')
    electric=max(low,min(high,math.floor(combined*preference+.5)))
    grouped.update({'Electric':electric,'Hybrid-electric':combined-electric})
    return [(kind,None) for kind,n in grouped.items() for _ in range(n)], dict(rule='Final fleet including growth; largest-remainder whole-visit rounding',
        hydrogen_share=h2,electric_based_share=electric_based,counts=grouped)


def generate(settings, seed, *, electric_mode='on-stand', elysian_settings=None):
    """Generate common Heart demand, then apply the optional fixed-only E9X overlay."""
    base,audit,excluded,info=_generate_heart(settings,seed)
    rows,audit,info=apply_deployment(base,audit,info,settings,seed,electric_mode,elysian_settings)
    return rows,audit,excluded,info


def generate_to_directory(settings, seed, directory, *, electric_mode='on-stand', elysian_settings=None):
    """Write the generated schedule, exclusions, mission audit and demand manifest."""
    schedule,audit,excluded,info=generate(settings,seed,electric_mode=electric_mode,elysian_settings=elysian_settings)
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    write_csv(directory/'generated_schedule.csv',schedule)
    write_csv(directory/'mission_audit.csv',audit)
    write_csv(directory/'source_exclusions.csv',excluded)
    write_csv(directory/'temporal_fleet_distribution.csv',info['temporal_balance']['periods'])
    info['source_hashes']={name:hashlib.sha256(table_file(settings,name).read_bytes()).hexdigest()
                          for name in ('source_workbook','aircraft_profiles_file','destinations_file')}
    (directory/'demand_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return directory/'generated_schedule.csv',info
