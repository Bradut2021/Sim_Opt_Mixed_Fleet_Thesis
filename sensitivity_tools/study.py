"""Reproduce the RTM infrastructure hypotheses and sensitivity experiments."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .paths import study_root
ROOT = study_root()
MODEL = ROOT / "model" / "src"
INPUT = ROOT / "inputs"
DESIGN = ROOT / "analysis" / "design.json"
ELECTRIC = {"Electric", "Hybrid-electric"}
STUDY_DAYS = ("2025-09-11", "2025-09-18", "2025-07-11", "2025-07-09", "2025-05-13", "2025-03-11")
LARGE_DELAY_MIN = 180.0
ONTIME_MIN = 15.0
MONTHS = ("jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec")


DAY_HOURS = 18
H2_TRACTORS = 2
OFFSITE_TRAVEL_MIN = 70.0
ALTERNATIVE_CHARGER = dict(capacity_kwh=1840.0, charging_power_kw=1000.0)


def offsite_cycle(rate, capacity_kg, travel_min=OFFSITE_TRAVEL_MIN):
    """Calculate the off-site trailer cycle time in minutes."""
    return travel_min + capacity_kg / rate


def rescaled_weights(reference, name, value):
    """Set one gate weight and proportionally rescale the remaining weights."""
    total = sum(reference.values())
    reference = {key: weight / total for key, weight in reference.items()}
    others = 1.0 - reference[name]
    if not 0.0 <= value <= 1.0 or others <= 0:
        raise ValueError(f"Gate weight {name}={value} cannot be rescaled")
    weights = {key: (value if key == name else weight * (1.0 - value) / others)
               for key, weight in reference.items()}
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"Gate weights for {name}={value} do not sum to one")
    return {key: round(weight, 10) for key, weight in weights.items()}


GLOBAL_STAGES = (200, 400, 800, 1600)
GLOBAL_SEED = 20261117
GLOBAL_METRICS = ("all_delay_regular", "all_large_delay", "electric_energy_extension", "hydrogen_turnaround")
ACCEPT_MEAN_DELAY_MIN = 15.0
ACCEPT_LARGE_DELAYS_PER_DAY = 1.0


def day_tag(date):
    """Format a schedule date as a case-name suffix."""
    year, month, day = date.split("-")
    return day + MONTHS[int(month) - 1]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def table(sheet, header_row):
    # Take the header from the selected workbook row.
    rows = list(sheet.values)
    headers = rows[header_row - 1]
    return [dict(zip(headers, row)) for row in rows[header_row:] if row and row[0]]


def prepare(points=None, per_input=10, *, case_factory=False):
    reference = json.loads((INPUT / "simulation_config.json").read_text(encoding="utf-8-sig"))
    generation = reference["schedule_generation"]
    for key in ("source_workbook", "aircraft_profiles_file", "destinations_file"):
        generation[key] = str(INPUT / Path(generation[key]).name)
    sys.path.insert(0, str(MODEL))
    from simopt_airport_operations.schedule_adapter import generate_to_directory
    from simopt_airport_operations.gate_planning import parse_gate_planning
    from .precision import default_plan
    reference_day = generation["source_date"]
    days = [dict(date=reference_day, suffix="", sensitivity=True)]
    days += [dict(date=date, suffix="_" + day_tag(date), sensitivity=False)
             for date in STUDY_DAYS if date != reference_day]
    if points is None and not case_factory:
        previews = {}
        for label, profile in (("baseline", "baseline"), ("high", "higher")):
            settings = dict(generation, profile=profile, aircraft_mode="heart_only")
            schedule_path, info = generate_to_directory(settings, reference["simulation"]["random_seed"],
                INPUT / ("preview_" + label))
            previews[label] = (read_csv(schedule_path), info)
        baseline, baseline_info = previews["baseline"]
        high, high_info = previews["high"]
        days[0]["turnarounds"] = baseline_info["paired_retained_turns"]
        day_previews = {}
        for day in days[1:]:
            for label, profile in (("baseline", "baseline"), ("high", "higher")):
                settings = dict(generation, profile=profile, aircraft_mode="heart_only", source_date=day["date"])
                _, info = generate_to_directory(settings, reference["simulation"]["random_seed"],
                    INPUT / ("preview_" + label + day["suffix"]))
                day["turnarounds"] = info["paired_retained_turns"]
                day_previews.setdefault(day["date"], {})[profile] = info
        fleet_plan = dict(rule="Seeded missions; baseline final shares; higher retained-market shares before growth",
            baseline=baseline_info, higher=high_info, other_days=day_previews)
        (ROOT / "analysis/fleet_plan.json").write_text(json.dumps(fleet_plan, indent=2))
        write_csv(INPUT / "baseline_schedule.csv", baseline)
        write_csv(INPUT / "higher_share_schedule.csv", high)

    common = deepcopy(reference)
    common["input_files"]["airport_layout"] = str(INPUT / "airport_h2_loop.xlsx")
    common["input_files"]["airport_gates"] = str(INPUT / "airport_h2_loop.xlsx")
    common["schedule_generation"]["aircraft_mode"] = "heart_only"
    common["on_stand_trucks"]["print_missions"] = False
    common["gate_assignment"]["score_normalisation"] = "block_time"
    common["simulation"]["duration_hours"] = DAY_HOURS
    e_fleet = common["on_stand_trucks"]["fleets"]["electric"]
    e_fleet.update(count=3, depot_capacity=3)
    h_fleet = common["on_stand_trucks"]["fleets"]["hydrogen"]
    h_fleet["count"] = H2_TRACTORS
    h_fleet["depot_capacity"] = H2_TRACTORS
    power = float(e_fleet["charging_power_kw"])
    depot_ratio = float(e_fleet["depot_charging_power_kw"]) / power
    rate0 = float(h_fleet["delivery_rate_kg_per_min"])
    trailer_kg = float(h_fleet["capacity_kg"])
    h_fleet["trailers"]["offsite_refill_time_min"] = round(offsite_cycle(rate0, trailer_kg), 6)
    remote = common["remote_service"]
    charger_gates = sorted(remote["fixed_charging_power_kw"], key=lambda gate: gate == remote.get("e9x_buffer_gate_id"))
    gate_power = {gate: float(remote["fixed_charging_power_kw"][gate]) for gate in charger_gates}
    reference_ports = {gate: gate_power[gate] for gate in ("A1", "A3")}
    remote["fixed_charging_power_kw"] = reference_ports
    fixed_power = reference_ports["A1"]
    cases = {}

    def add(name, demand="high", hydrogen="on-stand", electric="on-stand",
            policy="safety_aware", changes=None):
        config = deepcopy(common)
        schedule = "baseline_schedule.csv" if demand == "baseline" else "higher_share_schedule.csv"
        config["input_files"]["flight_schedule"] = str(INPUT / schedule)
        config["schedule_generation"]["profile"] = "baseline" if demand == "baseline" else "higher"
        config["infrastructure_services"] = {"hydrogen": hydrogen, "electric": electric}
        if changes:
            for keys, value in changes:
                target = config
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
        cases[name] = dict(config=config, policy=policy, demand=demand,
                           scenario="remote" if hydrogen == electric == "remote" else "on-stand")

    add("baseline_mobile", demand="baseline")
    add("baseline_fixed", demand="baseline", hydrogen="remote", electric="remote")
    add("high_mobile")
    add("high_fixed", hydrogen="remote", electric="remote")
    add("high_mobile_random", policy="random")
    add("high_fixed_random", hydrogen="remote", electric="remote", policy="random")
    for timing in ("arrival", "request"):
        add(f"high_allocation_{timing}", changes=[
            (["on_stand_trucks", "assignment_timing"], timing),
            (["on_stand_trucks", "selection_rule"], "workload")])
    add("high_trailers_2", changes=[(["on_stand_trucks","fleets","hydrogen","trailers","count"], H2_TRACTORS)])
    for suffix, mode in (("mobile", "on-stand"), ("fixed", "remote")):
        add(f"high_safety50_{suffix}", hydrogen=mode, electric=mode,
            changes=[(["safety_zones","hydrogen","outer_diameter_m"],50)])
    primary_cases = list(cases)

    for name,demand,hydrogen,electric in (
            ("baseline_deployed_mobile","baseline","on-stand","on-stand"),
            ("baseline_deployed_fixed","baseline","remote","remote"),
            ("high_e9x_fixed","high","remote","remote")):
        add(name,demand=demand,hydrogen=hydrogen,electric=electric,changes=[
            (["schedule_generation","aircraft_mode"],"elysian_fixed")])
        # Keep E9X substitutions in their own pairing group.
        cases[name]["demand"] = "deployment_"+demand
    deployment_cases = [n for n in cases if n not in primary_cases]
    deployment_comparisons = [dict(label=label,treatment=treatment,reference=reference_case,
        precision_metrics=["all_delay","other_delay"],
        metrics=["all_delay","all_turnaround","other_delay","other_turnaround",
                 "elysian_slots_delay","elysian_slots_turnaround","electric_energy_extension","electric_gate_wait"])
        for label,treatment,reference_case in (
            ("baseline_fixed_elysian_vs_heart","baseline_deployed_fixed","baseline_fixed"),
            ("higher_fixed_elysian_vs_heart","high_e9x_fixed","high_fixed"))]

    day_cases = []
    for day in days[1:]:
        for name in primary_cases:
            case = deepcopy(cases[name])
            case["config"]["schedule_generation"]["source_date"] = day["date"]
            case["demand"] = case["demand"] + day["suffix"]
            cases[name + day["suffix"]] = case
            day_cases.append(name + day["suffix"])

    turnaround = common["turnaround"]
    factors = {
        "h2_rate": (rate0, (60., 180.), "kg/min; off-site cycle follows"),
        "safety_diameter": (float(common["safety_zones"]["hydrogen"]["outer_diameter_m"]), (20., 60.), "m"),
        "h2_phase_scale": (1.0, (1.0, 2.0), "x connection, purge and chill-down times (minimum = x1)"),
        "handling_shift": (0.0, (-10., 10.), "min added to ground handling"),
        "fixed_power": (fixed_power, (1000., 3000.), "kW per charger gate"),
        "mobile_power": (power, (1000., 2000.), "kW; depot power follows"),
        "mobile_capacity": (float(e_fleet["capacity_kwh"]), (1000., 3000.), "kWh usable"),
        "growth_h2_share": (float(common["schedule_generation"]["higher_share"]["growth_hydrogen_fraction"]),
                            (0., 0.5), "share of added flights flown by hydrogen aircraft"),
    }
    count_fields = {"mobile_chargers": "electric", "h2_tractors": "hydrogen", "saf_trucks": "saf"}
    counts = {"mobile_chargers": (e_fleet["count"], (1, 5), "units"),
              "h2_tractors": (h_fleet["count"], (1, 3), "tractors"),
              "trailers": (h_fleet["trailers"]["count"], (1, 6), "trailers"),
              "saf_trucks": (common["on_stand_trucks"]["fleets"]["saf"]["count"], (1, 3), "trucks")}
    planner = parse_gate_planning(common["gate_assignment"])
    planner_factors = {"gate_buffer": (float(planner["gate_buffer_min"]), None, "min"),
                       "safety_buffer": (float(planner["safety_buffer_min"]), None, "min")}
    # Rescale the remaining weights proportionally.
    reference_weights = dict(planner["score_weights"])
    weight_factors = {"weight_" + key: (float(value), None, "weight")
                      for key, value in reference_weights.items()}

    def h2_supply(rate):
        return [(["remote_service","hydrogen_refueling_rate_kg_per_min"],rate),
                (["on_stand_trucks","fleets","hydrogen","delivery_rate_kg_per_min"],rate),
                (["on_stand_trucks","fleets","hydrogen","trailers","offsite_refill_time_min"],
                 round(offsite_cycle(rate, trailer_kg), 6))]

    def shifted(spec, shift):
        return {**spec, **{key: round(spec[key] + shift, 6) for key in ("minimum", "mode", "maximum")}}

    def handling_shift(shift):
        changes = [(["turnaround","parallel_handling_by_code",code,"critical_path_total_min"],
                    shifted(spec["critical_path_total_min"], shift))
                   for code, spec in turnaround["parallel_handling_by_code"].items()]
        for code, tasks in turnaround.get("hydrogen_ground_tasks_by_code", {}).items():
            changes.append((["turnaround","hydrogen_ground_tasks_by_code",code,"loading_min"],
                            shifted(tasks["loading_min"], shift)))
            changes.append((["turnaround","hydrogen_passenger_by_code",code,"passenger_boarding"],
                            shifted(turnaround["hydrogen_passenger_by_code"][code]["passenger_boarding"], shift)))
        return changes

    def variations(factor, value):
        if factor == "h2_rate":
            return h2_supply(value)
        if factor == "safety_diameter":
            return [(["safety_zones","hydrogen","outer_diameter_m"],value)]
        if factor == "h2_phase_scale":
            phases = common["safety_zones"]["hydrogen"]["phase_durations_min"]
            return [(["safety_zones","hydrogen","phase_durations_min"],
                     {phase: round(minutes * value, 6) for phase, minutes in phases.items()})]
        if factor == "handling_shift":
            return handling_shift(value)
        if factor == "fixed_power":
            return [(["remote_service","fixed_charging_power_kw"],dict.fromkeys(reference_ports, value))]
        if factor == "fixed_charger_gates":
            return [(["remote_service","fixed_charging_power_kw"],{gate: gate_power[gate] for gate in charger_gates[:value]})]
        if factor == "mobile_power":
            return [(["on_stand_trucks","fleets","electric","charging_power_kw"],value),
                    (["on_stand_trucks","fleets","electric","depot_charging_power_kw"],round(value*depot_ratio,6))]
        if factor == "mobile_capacity":
            return [(["on_stand_trucks","fleets","electric","capacity_kwh"],value)]
        if factor == "growth_h2_share":
            return [(["schedule_generation","higher_share","growth_hydrogen_fraction"],value)]
        if factor == "trailers":
            return [(["on_stand_trucks","fleets","hydrogen","trailers","count"],value)]
        if factor == "gate_buffer":
            return [(["gate_assignment","gate_buffer_min"],value)]
        if factor == "safety_buffer":
            return [(["gate_assignment","safety_buffer_min"],value)]
        if factor == "planning_window":
            return [(["gate_assignment","planning_window_hours"],value)]
        if factor in weight_factors:
            return [(["gate_assignment","score_weights"],
                     rescaled_weights(reference_weights, factor[len("weight_"):], value))]
        if factor in count_fields:
            fleet = ["on_stand_trucks","fleets",count_fields[factor]]
            changes = [(fleet+["count"],value)]
            if factor == "mobile_chargers":
                changes.append((fleet+["depot_capacity"],value))
            # Drop overrides for vehicles removed by this sweep.
            overrides = common["on_stand_trucks"]["fleets"][count_fields[factor]].get("vehicle_overrides")
            if overrides:
                changes.append((fleet+["vehicle_overrides"],
                    {key: item for key, item in overrides.items() if int(key.rsplit("_",1)[-1]) <= value}))
            return changes
        raise ValueError(factor)

    def infrastructure(mode, electric_mode=None):
        remote_h2 = "remote" if mode == "fixed" else "on-stand"
        return dict(hydrogen=remote_h2, electric=electric_mode or remote_h2)

    def build_sample(row):
        changes = h2_supply(row["h2_rate"])
        for factor in (*factors, *counts):
            if factor != "h2_rate":
                changes += variations(factor, row[factor])
        if row["mode"] == "fixed" and "fixed_charger_gates" in row:
            gates = charger_gates[:int(row["fixed_charger_gates"])]
            changes.append((["remote_service", "fixed_charging_power_kw"],
                            dict.fromkeys(gates, row["fixed_power"])))
        add(row["case"], **infrastructure(row["mode"]), changes=changes)
        return cases.pop(row["case"])

    if case_factory:
        return build_sample

    oat_values = {
        "h2_rate": [60, 84, 90, 120, 150, 180],
        "safety_diameter": [20, 30, 40, 50, 60],
        "h2_phase_scale": [1, 1.25, 1.5, 2],
        "handling_shift": [-10, -5, 0, 5, 10],
        "fixed_power": [1000, 1500, 2000, 2400, 3000],
        "fixed_charger_gates": list(range(1, len(charger_gates)+1)),
        "mobile_power": [1000, 1200, 1400, 1600, 1800, 2000],
        "mobile_capacity": [1000, 1500, 1840, 2000, 2500, 3000],
        "growth_h2_share": [0, 0.1667, 0.3333, 0.5],
        "mobile_chargers": [1, 2, 3, 4, 5],
        "h2_tractors": [1, 2, 3],
        "trailers": [2, 3, 4, 5, 6],
        "saf_trucks": [1, 2, 3],
        "gate_buffer": [0, 2.5, 5, 10],
        "safety_buffer": [0, 1, 2, 5],
        "planning_window": [2, 4, 8, 12],
    }
    for factor, (value, bounds, unit) in weight_factors.items():
        oat_values[factor] = [round(value*multiple,8) for multiple in (0, 0.5, 1, 2)]
    references = {**{key: item[0] for key, item in {**factors, **counts, **planner_factors, **weight_factors}.items()},
                  "fixed_charger_gates": len(reference_ports),
                  "planning_window": common["gate_assignment"]["planning_window_hours"]}
    for factor, values in oat_values.items():
        if not any(math.isclose(float(v), float(references[factor])) for v in values):
            raise ValueError(f"Sweep for {factor} must include its reference value {references[factor]}")
    mobile_only = ("mobile_power","mobile_capacity","trailers","mobile_chargers","h2_tractors")
    fixed_only = ("fixed_power","fixed_charger_gates")
    wide = []
    for factor, values in oat_values.items():
        modes = ("fixed",) if factor in fixed_only else ("mobile",) if factor in mobile_only else ("mobile","fixed")
        for mode in modes:
            for value in values:
                name = f"sweep_{factor}_{mode}_{value}"
                add(name, **infrastructure(mode), changes=variations(factor,value))
                baseline_case = "high_" + mode
                wide.append(dict(case=name,factor=factor,mode=mode,value=value,reference=references[factor],
                                 unit=(factors.get(factor) or counts.get(factor) or (None,None,""))[2],
                                 baseline_case=baseline_case))
    policies = []
    for mode in ("mobile","fixed"):
        for policy in ("safety_aware","shortest_taxi","random"):
            name = f"policy_{mode}_{policy}"
            add(name, **infrastructure(mode), policy=policy)
            policies.append(dict(case=name, mode=mode, policy=policy, baseline_case="high_"+mode))
    concepts = [dict(case="high_mobile", mode="mobile", concept="Reference: 1 MWh usable at 2 MW",
                     capacity_kwh=float(e_fleet["capacity_kwh"]), power_kw=power,
                     depot_power_kw=float(e_fleet["depot_charging_power_kw"]), baseline_case="high_mobile")]
    name = "concept_mobile_larger_slower"
    add(name, changes=[(["on_stand_trucks","fleets","electric",key],value)
                       for key,value in ALTERNATIVE_CHARGER.items()])
    concepts.append(dict(case=name, mode="mobile", concept="Alternative: 1.84 MWh usable at 1 MW",
                         capacity_kwh=ALTERNATIVE_CHARGER["capacity_kwh"], power_kw=ALTERNATIVE_CHARGER["charging_power_kw"],
                         depot_power_kw=float(e_fleet["depot_charging_power_kw"]), baseline_case="high_mobile"))
    grid = []
    for diameter in (20,30,40,50,60):
        for rate in (60,84,180):
            for mode in ("mobile","fixed"):
                name=f"grid_{mode}_{diameter}_{rate}"
                add(name, **infrastructure(mode),
                    changes=variations("h2_rate",rate)+variations("safety_diameter",diameter))
                grid.append(dict(case=name,mode=mode,diameter=diameter,rate=rate))
    bounds = {**{key: item[1] for key, item in factors.items()}, **{key: item[1] for key, item in counts.items()}}
    global_active = {"mobile": ["h2_rate","safety_diameter","h2_phase_scale","handling_shift","growth_h2_share",
                                "mobile_power","mobile_capacity","mobile_chargers","h2_tractors","trailers","saf_trucks"],
                     "fixed": ["h2_rate","safety_diameter","h2_phase_scale","handling_shift","growth_h2_share",
                               "fixed_power","saf_trucks"]}
    if points is not None:
        samples = []
        global_cases = {}
        for point in points.to_dict("records"):
            for mode in global_active:
                name = f"lhs_{mode}_{point['index']:04d}"
                row = dict(point, case=name, mode=mode)
                global_cases[name] = build_sample(row)
                samples.append(row)
        return samples, global_cases

    from .screened_lhs import MARGINS
    global_samples = []
    global_sampling = dict(method="Screened Latin hypercube", seed=GLOBAL_SEED,
                           per_input=per_input, margins=dict(MARGINS), metrics=list(GLOBAL_METRICS),
                           stopping_rule="Complete every predeclared LHS point and seed",
                           acceptable=dict(mean_delay_min=ACCEPT_MEAN_DELAY_MIN,
                                           large_delays_per_day=ACCEPT_LARGE_DELAYS_PER_DAY))

    from datetime import date
    design=dict(created=date.today().isoformat(),cases=cases,primary_cases=primary_cases,
                days=days,day_cases=day_cases,sensitivity_day=reference_day,
                deployment_cases=deployment_cases,deployment_comparisons=deployment_comparisons,sweeps=wide,grid=grid,
                global_samples=global_samples,
                policies=policies, concepts=concepts, factors=factors, counts=counts, oat_values=oat_values,
                global_candidates=global_active, global_active=global_active, global_sampling=global_sampling, offsite_travel_min=OFFSITE_TRAVEL_MIN,
                large_delay_min=LARGE_DELAY_MIN, ontime_min=ONTIME_MIN,
                weight_factors=weight_factors, planner_factors=planner_factors, primary_replications=100,sensitivity_replications=100,
                global_replications=100,confidence_level=.95,alpha=.05,
                practical_delay_difference_min=1.0,
                scope=baseline_info["scope"],
                study_version="paired_heart_elysian_v1", fleet_plan=fleet_plan, precision_plan=default_plan(),
                higher_share_rule=fleet_plan["rule"],
                hypothesis_family="Holm over the days of each hypothesis; H3 uses one cross-day test",
                seeds=dict(main=list(range(1001,1101)),
                           sensitivity=list(range(1001,1101)),global_samples=list(range(1001,1101))))
    DESIGN.write_text(json.dumps(design,indent=2),encoding="utf-8")
    counts=[]
    for label, schedule in [("baseline",baseline),("higher",high)]:
        counts.append(dict(demand=label,flights=len(schedule),**{
            kind:sum(r["Aircraft Type"]==kind for r in schedule)
            for kind in ("Conventional","Hydrogen","Electric","Hybrid-electric")}))
    write_csv(ROOT/"fleet_composition.csv", counts)
    print(json.dumps(counts),flush=True)


def union(intervals):
    total=0.0
    right=-math.inf
    for start,end in sorted(intervals):
        total += max(0,end-max(start,right))
        right=max(right,end)
    return total


def extract(directory):
    aircraft=read_csv(directory/"aircraft_results.csv")
    assert aircraft, "No aircraft results"
    summary=read_csv(directory/"run_summary.csv")[0]
    day_end=float(summary["observation_end_min"])
    for row in aircraft:
        row["cancelled"]=row["completed"]!="True"
        if row["cancelled"]:
            row["departure_delay_min"]=max(0.0, day_end-float(row["etd_min"]))
    groups={
        "all":aircraft,
        "hydrogen":[r for r in aircraft if r["aircraft_type"]=="Hydrogen"],
        "non_hydrogen":[r for r in aircraft if r["aircraft_type"]!="Hydrogen"],
        "electric":[r for r in aircraft if r["aircraft_type"] in ELECTRIC],
        "saf":[r for r in aircraft if r["aircraft_type"]=="Conventional"],
    }
    manifest = directory / "demand/demand_manifest.json"
    demand = json.loads(manifest.read_text()) if manifest.exists() else {}
    selected=set(demand.get("elysian_deployment",{}).get("candidate_slots",[]))
    groups["elysian_slots"]=[r for r in aircraft if r["aircraft_id"] in selected]
    groups["other"]=[r for r in aircraft if r["aircraft_id"] not in selected]
    activities=read_csv(directory/"activity_log.csv")
    direct_safety={}
    mobile_wait={}
    for row in activities:
        start,end=float(row["start_min"]),float(row["observed_end_min"])
        if end<=start:
            continue
        category=row["category"]
        context=json.loads(row["context"])
        if category in ("route_wait_in","route_wait_out","route_wait_remote") or (
                category=="constraint_wait" and context.get("zone_ids")):
            direct_safety.setdefault(row["aircraft_key"],[]).append((start,end))
        if category in ("truck_queue_wait","truck_travel_wait"):
            mobile_wait.setdefault(row["aircraft_key"],[]).append((start,end))
    # Merge direct and assigned-truck safety waits before summing.
    truck_safety = truck_safety_wait_intervals(directory, mobile_wait)
    for key, intervals in truck_safety.items():
        direct_safety.setdefault(key, []).extend(intervals)
    result={}
    for name,rows in groups.items():
        result[f"n_{name}"]=len(rows)
        result[f"{name}_cancelled"]=sum(r["cancelled"] for r in rows)
        if not rows:
            continue
        for field,metric in [("departure_delay_min","delay"),("gate_wait_observed_min","gate_wait"),
                             ("energy_extension_observed_min","energy_extension")]:
            values=[float(r[field]) for r in rows if r.get(field) not in (None,"")]
            result[f"{name}_{metric}"]=float(np.mean(values)) if values else None
        # Clip unfinished turnarounds to the observation horizon.
        turnarounds=[min(float(r["service_finish_min"]) if r.get("service_finish_min") else day_end, day_end)
                     -float(r["service_start_min"]) for r in rows if r.get("service_start_min")]
        result[f"{name}_turnaround"]=float(np.mean(turnarounds)) if turnarounds else None
        result[f"{name}_safety_wait"]=float(np.mean([union(direct_safety.get(r["aircraft_key"],[])) for r in rows]))
        result[f"{name}_truck_safety_wait"]=float(np.mean([union(truck_safety.get(r["aircraft_key"],[])) for r in rows]))
        result[f"{name}_mobile_wait"]=float(np.mean([union(mobile_wait.get(r["aircraft_key"],[])) for r in rows]))
        result[f"{name}_delay_p95"]=float(np.quantile([float(r["departure_delay_min"]) for r in rows],.95))
        delays=[float(r["departure_delay_min"]) for r in rows]
        large=[r["cancelled"] or float(r["departure_delay_min"])>=LARGE_DELAY_MIN for r in rows]
        regular=[d for d,flag in zip(delays,large) if not flag]
        result[f"{name}_delay_regular"]=float(np.mean(regular)) if regular else None
        result[f"{name}_large_delay"]=sum(large)
        result[f"{name}_ontime_share"]=float(np.mean([not row["cancelled"] and d<=ONTIME_MIN for row, d in zip(rows, delays)]))
    result["departures_after_2100"]=sum(not r["cancelled"] and float(r["atd_min"])>900 for r in aircraft)
    result["cancelled"]=sum(r["cancelled"] for r in aircraft)
    result["cancelled_ids"]=sorted(r["aircraft_id"] for r in aircraft if r["cancelled"])
    # Hash handling draws by aircraft for the pairing check.
    result["sampled_handling_fingerprint"]=hashlib.sha256(json.dumps([
        (r["aircraft_id"], r.get("sampled_service_durations_json") or
         (r["sampled_deboarding_min"], r["sampled_boarding_min"]))
        for r in sorted(aircraft, key=lambda row: (row["aircraft_id"], row["eta_min"]))
    ]).encode()).hexdigest()
    result['other_handling_fingerprint']=hashlib.sha256(json.dumps([
        (row['aircraft_id'],row.get('sampled_service_durations_json'))
        for row in sorted(groups['other'],key=lambda row:row['aircraft_id'])
    ]).encode()).hexdigest()
    manifest = directory / "demand/demand_manifest.json"
    if manifest.exists():
        demand = json.loads(manifest.read_text())
        assert len(aircraft) == demand["total_turns"], "Generated demand was not fully represented"
        result["demand_fingerprint"] = demand["demand_fingerprint"]
        result["demand_counts"] = demand["counts"]
        result["base_demand_fingerprint"] = demand["base_demand_fingerprint"]
        result["timetable_fingerprint"] = demand["timetable_fingerprint"]
        result["elysian_slots"] = demand["elysian_deployment"]["candidate_slots"]
        result["elysian_count"] = demand["elysian_deployment"]["count"]
    else:
        result["demand_fingerprint"] = "legacy_fixed_schedule"
    result["scheduled_turnarounds"]=len(aircraft)
    result["departures"]=len(aircraft)-result["cancelled"]
    result["unfinished"]=int(summary["unfinished"])
    assert result["unfinished"]==result["cancelled"], "Cancelled aircraft must match the run summary"
    for key in ("hydrogen_delivered_kg","electric_delivered_kwh","trailer_wait_observed_min",
                "remote_h2_utilization_pct","truck_replenishments"):
        if summary.get(key):
            result[key]=float(summary[key])
    visits=read_csv(directory/"remote_stand_visits.csv")
    result["remote_visits"]=len(visits)
    services=read_csv(directory/"energy_services.csv")
    result["providers"]=sorted({row["provider_type"] for row in services})
    result["total_energy_service_count"]=len(services)
    return result


def truck_safety_wait_intervals(directory, mobile_wait):
    """Attribute logged outbound road holds to the aircraft's service-ready waits."""
    # Intersect road holds with the assigned aircraft's service wait.
    intervals = {}
    for movement in read_csv(Path(directory) / "truck_route_events.csv"):
        key = movement["aircraft_key"]
        if movement["movement"] != "outbound" or not key:
            continue
        for wait in json.loads(movement.get("safety_wait_intervals") or "[]"):
            for start, end in mobile_wait.get(key, ()):
                left = max(start, float(wait["start_min"]))
                right = min(end, float(wait["end_min"]) if wait.get("end_min") is not None else end)
                if right > left:
                    intervals.setdefault(key, []).append((left, right))
    return intervals


def run_one(name, case, seed):
    config=deepcopy(case["config"])
    signature=hashlib.sha256(json.dumps({"case":case,"seed":seed},sort_keys=True).encode()).hexdigest()
    record_path=ROOT/"replications"/name/f"seed{seed}.json"
    if record_path.exists():
        old=json.loads(record_path.read_text())
        if old.get("signature")==signature:
            return old
        raise RuntimeError(f"Stored run differs from design: {name} {seed}")
    (ROOT/"scratch").mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=f"{name}_{seed}_",dir=ROOT/"scratch"))
    config_path=work/"config.json"
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    environment=dict(os.environ,PYTHONPATH=str(MODEL),PYTHONDONTWRITEBYTECODE="1",
                     PYTHONHASHSEED="1",PYTHONIOENCODING="utf-8",MPLBACKEND="Agg",
                     OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                     MPLCONFIGDIR=str(ROOT/"scratch"/f"mpl_{seed%8}"))
    output=work/"output"
    args=[sys.executable,"-B","-m","simopt_airport_operations","--config-file",str(config_path),
          "--scenario",case["scenario"],
          "--gate-policy",case["policy"],"--seed",str(seed),"--results-dir",str(output)]
    if not config.get("schedule_generation", {}).get("enabled", False):
        args += ["--fs", config["input_files"]["flight_schedule"]]
    started=time.monotonic()
    with (work/"run.log").open("w",encoding="utf-8") as log:
        completed=subprocess.run(args,env=environment,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if completed.returncode:
        raise RuntimeError(f"{name}/{seed}\n"+(work/"run.log").read_text(encoding="utf-8")[-5000:])
    result=dict(case=name,seed=seed,signature=signature,elapsed_seconds=time.monotonic()-started,
                **extract(output))
    record_path.parent.mkdir(parents=True,exist_ok=True)
    archive=ROOT/"raw_runs"/name/f"seed{seed}.zip"
    archive.parent.mkdir(parents=True,exist_ok=True)
    # Publish the seed record after saving its raw archive.
    with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=3) as saved:
        for path in work.rglob("*"):
            if path.is_file():
                saved.write(path,path.relative_to(work))
    temporary_record=record_path.with_suffix(".json.tmp")
    temporary_record.write_text(json.dumps(result,indent=2),encoding="utf-8")
    temporary_record.replace(record_path)
    assert work.resolve().is_relative_to((ROOT/"scratch").resolve())
    shutil.rmtree(work)
    return result


def run(phase, workers):
    manifest=ROOT/"verification"/"verification.json"
    if manifest.exists():
        for item in json.loads(manifest.read_text())["hashes"]:
            if item["file"].startswith(("inputs", "model")):
                path=ROOT/item["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest()!=item["sha256"]:
                    raise RuntimeError(f"Input/model snapshot changed; use a new study folder: {path}")
    design=json.loads(DESIGN.read_text())
    cases=design["cases"]
    if phase=="main":
        tasks=[(name,seed) for name in design["primary_cases"]+design["deployment_cases"]+design.get("day_cases",[])
               for seed in design["seeds"]["main"]]
    elif phase=="sensitivity":
        items=design["sweeps"]+design["grid"]+design.get("policies",[])+design.get("concepts",[])
        names=list(dict.fromkeys([item["case"] for item in items]
                                 +[item["baseline_case"] for item in items if "baseline_case" in item]))
        tasks=[(name,seed) for name in names for seed in design["seeds"]["sensitivity"]]
    else:
        raise ValueError(phase)
    execute(design, tasks, phase, workers)


def execute(design, tasks, phase, workers):
    cases=design["cases"]
    def normalized(value):
        # Canonicalise equivalent numeric inputs before matching cases.
        if isinstance(value,dict):
            return {key:normalized(item) for key,item in value.items()}
        if isinstance(value,list):
            return [normalized(item) for item in value]
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            return float(value)
        return value

    first={}
    canonical={}
    for name,case in cases.items():
        key=json.dumps(normalized(case),sort_keys=True)
        canonical[name]=first.setdefault(key,name)
    jobs=defaultdict(list)
    for name,seed in tasks:
        jobs[(canonical[name],seed)].append(name)
    began=time.monotonic()
    last_notice=began
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(run_one,name,cases[name],seed):(name,seed) for name,seed in jobs}
        for i,future in enumerate(as_completed(pending),1):
            try:
                result=future.result()
                # Link each case alias to the replication it reuses.
                for alias in jobs[pending[future]]:
                    if alias==result["case"]:
                        continue
                    record=dict(result,case=alias,raw_run_case=result["case"])
                    record["signature"]=hashlib.sha256(json.dumps(
                        {"case":cases[alias],"seed":result["seed"]},sort_keys=True).encode()).hexdigest()
                    location=ROOT/"replications"/alias/f"seed{result['seed']}.json"
                    location.parent.mkdir(parents=True,exist_ok=True)
                    temporary_record=location.with_suffix(".json.tmp")
                    temporary_record.write_text(json.dumps(record,indent=2),encoding="utf-8")
                    temporary_record.replace(location)
            except Exception:
                for job in pending:
                    job.cancel()
                raise
            if time.monotonic()-last_notice>=10 or i==len(jobs):
                print(f"{phase}: {i}/{len(jobs)} distinct results checked (completed runs reused), {time.monotonic()-began:.0f}s",flush=True)
                last_notice=time.monotonic()

