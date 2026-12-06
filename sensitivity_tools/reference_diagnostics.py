"""Summarise resource utilisation and hydrogen turnaround from archived runs."""
import argparse
import csv
import io
import json
import statistics
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path


DAYS = {"": "11 Sep", "_11mar": "11 Mar", "_13may": "13 May", "_09jul": "9 Jul",
        "_11jul": "11 Jul", "_18sep": "18 Sep"}


def rows(archive, name):
    with archive.open(f"output/{name}.csv") as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))


def duration(intervals, lower, upper):
    """Measure the union of intervals inside the observation window."""
    end_seen = lower
    total = 0.0
    for start, end in sorted(intervals):
        total += max(0.0, min(upper, end) - max(end_seen, start))
        end_seen = max(end_seen, end)
    return total


def interval(row, start, end, horizon):
    return float(row[start]), float(row[end] or horizon)


def check_close(actual, expected, context):
    if abs(actual - expected) > 1e-5:
        raise ValueError(f"{context}: {actual} versus {expected}")


def read_run(path):
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("output/run_metadata.json").decode("utf-8-sig"))
        origin = datetime.fromisoformat(meta["simulation_start_datetime"])
        horizon = float(meta["observation_end_min"])
        lower, upper = [(origin.replace(hour=hour, minute=0, second=0, microsecond=0)
                         - origin).total_seconds()/60 for hour in (9, 21)]
        if lower < 0 or upper > horizon:
            raise ValueError(f"{path}: incomplete operating window")
        busy = defaultdict(list)
        for table, start, end in (("truck_missions","dispatched_min","cycle_end_min"),
                                  ("truck_replenishments","requested_min","end_min"),
                                  ("truck_route_events","start_min","end_min")):
            for row in rows(archive, table):
                if row["truck_id"] and row[start]:
                    busy[row["truck_id"]].append(interval(row, start, end, horizon))
        fleets = defaultdict(list)
        for truck in rows(archive, "truck_results"):
            spans = busy[truck["truck_id"]]
            check_close(duration(spans, 0, horizon), horizon - float(truck["idle_observed_min"]),
                        (path, truck["truck_id"]))
            fleets[truck["energy_type"]].append(duration(spans, lower, upper))
        resources = {fuel: (len(minutes), statistics.mean(minutes))
                     for fuel, minutes in fleets.items()}
        reserved = [interval(r, "reserved_min", "released_min", horizon)
                    for r in rows(archive,"remote_stand_visits") if r["reserved_min"]]
        fixed = list(rows(archive, "fixed_charger_results"))
        if fixed or reserved:
            resources["RH1 reservation"] = (1, duration(reserved, lower, upper))
        energy = list(rows(archive,"energy_services")) if fixed else []
        for gate in fixed:
            spans = [interval(r,"transfer_start_min","transfer_end_min",horizon)
                     for r in energy if r["energy_type"]=="electric" and
                     r["gate_id"]==gate["gate_id"] and r["transfer_start_min"]]
            check_close(sum(b-a for a,b in spans),float(gate["busy_min"]), (path,gate))
            resources["Charging port " + gate["gate_id"]] = (int(gate["capacity"]),
                sum(duration([(a,b)],lower,upper) for a,b in spans)/int(gate["capacity"]))

        hydrogen = {r["aircraft_key"]:r for r in rows(archive,"aircraft_results")
                    if r["aircraft_type"]=="Hydrogen"}
        regular = {k:r for k,r in hydrogen.items() if r["completed"]=="True"
                   and float(r["departure_delay_min"])<180}
        spans = defaultdict(lambda: defaultdict(list))
        phase_count = Counter()
        groups = {"truck_queue_wait":"truck_queue","truck_travel_wait":"truck_arrival",
                  "remote_capacity_wait":"rh1_queue","remote_travel":"remote_taxi",
                  "taxi_in":"runway_taxi","taxi_out":"runway_taxi","gate_wait":"gate_wait",
                  "schedule_wait":"schedule_hold","constraint_wait":"other_wait",
                  "route_wait_in":"other_wait","route_wait_out":"other_wait",
                  "route_wait_remote":"other_wait","taxi_conflict_wait":"other_wait"}
        for event in rows(archive,"activity_log"):
            key = event["aircraft_key"]
            if key not in regular:
                continue
            label, cat = event["label"], event["category"]
            if cat=="activity":
                if label in ("Hydrogen refueling","Remote hydrogen refueling"):
                    group = "transfer"
                    phase_count[key] += 1
                elif label.startswith("Hydrogen "):
                    group = "connection_purging_chill_disconnect"
                else:
                    group = "handling"
            else:
                group = groups[cat]
            spans[key][group].append(interval(event,"start_min","observed_end_min",horizon))

        means = defaultdict(list)
        timetable = defaultdict(list)
        for key,r in regular.items():
            ata, atd, eta, etd = (float(r[v]) for v in ("ata_min","atd_min","eta_min","etd_min"))
            data = {g:duration(spans[key][g], ata, atd) for g in
                    {*groups.values(),"handling","transfer","connection_purging_chill_disconnect"}}
            check_close(sum(data.values()),atd-ata,(path,key,"aircraft time budget"))
            data.update(actual_ground=atd-ata, scheduled_ground=etd-eta, arrival_offset=ata-eta,
                        early_departure_correction=max(0,etd-atd), delay=float(r["departure_delay_min"]),
                        multiple_deliveries_pct=100.0*(phase_count[key]>1))
            check_close(data["delay"], max(0,atd-etd),(path,key,"delay"))
            band = ("60 min or less" if etd-eta<=60 else
                    "Over 60 and below 90 min" if etd-eta<90 else "90 min or more")
            timetable[band].append((etd-eta,data["delay"],data["schedule_hold"]))
            for k,v in data.items():
                means[k].append(v)
        return (resources,{k:statistics.mean(v) for k,v in means.items()},
                len(regular),len(hydrogen),timetable)


def summarize(job):
    root, fleet, concept, suffix = job
    case = root / (fleet+"_"+concept+suffix)
    paths = sorted(case.glob("seed*.zip"))
    if not paths:
        raise FileNotFoundError(case)
    resource_runs, delay_runs = defaultdict(list),defaultdict(list)
    regular_count = total_count = contributing = 0
    band_visits = defaultdict(list)
    for path in paths:
        resources, means, regular, total, timetable = read_run(path)
        for band, values in timetable.items():
            band_visits[band].extend(values)
        for key, record in resources.items():
            resource_runs[key].append(record)
        for key, value in means.items():
            delay_runs[key].append(value)
        regular_count += regular
        total_count += total
        contributing += bool(regular)
    info = dict(day=DAYS[suffix], fleet={"high":"Intensive","baseline":"Baseline"}[fleet],
                concept=concept.title(),replications=len(paths))
    vehicles = []
    for key, data in resource_runs.items():
        units,mins = zip(*data)
        if len(set(units))!=1 or len(data)!=len(paths):
            raise ValueError(f"{case}: inconsistent deployed fleet for {key}")
        busy = statistics.mean(mins)
        vehicles.append(dict(**info,resource=key,units=units[0],busy_min_per_unit=busy,
                             utilization_pct=100*busy/720,idle_or_free_pct=100*(1-busy/720)))
    delay = dict(**info,contributing_replications=contributing,regular_visits=regular_count,
                 all_hydrogen_visits=total_count,
                 **{key:statistics.mean(values) for key,values in sorted(delay_runs.items())})
    print(case.name, len(paths), flush=True)
    bands = []
    for band, visits in band_visits.items():
        scheduled, delays, holds = zip(*visits)
        bands.append(dict(**info,scheduled_ground_band=band,visits=len(visits),
                          mean_scheduled_ground_min=statistics.mean(scheduled),
                          mean_delay_min=statistics.mean(delays),mean_schedule_hold_min=statistics.mean(holds)))
    return vehicles,delay,bands


def save(path, records):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_runs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    jobs = [(args.raw_runs,fleet,concept,suffix) for suffix in DAYS
            for fleet in ("baseline","high") for concept in ("mobile","fixed")]
    args.output.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(summarize,jobs))
    save(args.output/"resource_utilisation.csv",[r for resources,_,_ in result for r in resources])
    save(args.output/"hydrogen_time_budget.csv",[delay for _,delay,_ in result])
    save(args.output/"hydrogen_timetable_bands.csv",[r for _,_,bands in result for r in bands])
