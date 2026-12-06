"""Screen infrastructure inputs using paired, constrained Morris trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .screened_lhs import exclusive_run, model_digest

METHOD = "Constrained Morris elementary effects v2"
METRIC_LABELS = {
    "all_delay_regular": ("Regular departure delay", "min"),
    "all_large_delay": ("Severe disruptions", "disruptions per day"),
}
MARGINS = dict.fromkeys(METRIC_LABELS, 1.0)
REVISED_BOUNDS = {
    "h2_rate": (60.0, 180.0),
    "trailers": (2, 6),
    "fixed_power": (2000.0, 4000.0),
}


def candidate_specs(design):
    specs = {**design["factors"], **design["counts"]}
    for name, bounds in REVISED_BOUNDS.items():
        reference, _, unit = specs[name]
        if not bounds[0] <= reference <= bounds[1]:
            raise ValueError(f"Reference for {name} falls outside its revised range.")
        specs[name] = (reference, bounds, unit)
    gates = design["oat_values"]["fixed_charger_gates"]
    reference = next(row["reference"] for row in design["sweeps"]
                     if row["factor"] == "fixed_charger_gates")
    specs["fixed_charger_gates"] = (reference, (min(gates), max(gates)), "gates")
    integers = set(design["counts"]) | {"fixed_charger_gates"}
    active = {mode: factors.copy() for mode, factors in design["global_active"].items()}
    active["fixed"].append("fixed_charger_gates")
    return specs, integers, active


def sample_trajectories(specs, integers, active, trajectories, sampling_seed):
    """Generate feasible trajectories that change one input per step."""
    cases = []
    for mode_index, (mode, factors) in enumerate(active.items()):
        for index in range(trajectories):
            rng = np.random.default_rng(np.random.SeedSequence([sampling_seed, mode_index, index]))
            for _ in range(1000):
                point = {name: spec[0] for name, spec in specs.items()}
                steps = {}
                for name in factors:
                    _, (low, high), _ = specs[name]
                    if name in integers:
                        # Step between adjacent integer fleet sizes.
                        start = int(rng.integers(low, high))
                        end = start + 1
                    else:
                        grid = np.linspace(low, high, 4)
                        level = rng.integers(2)
                        start, end = float(grid[level]), float(grid[level + 2])
                    if rng.integers(2):
                        start, end = end, start
                    point[name], steps[name] = start, end
                path = [dict(point, changed_factor="")]
                for name in rng.permutation(factors):
                    name = str(name)
                    point[name] = steps[name]
                    path.append(dict(point, changed_factor=name))
                if all(row["trailers"] >= row["h2_tractors"] for row in path):
                    break
            else:
                raise ValueError(f"Could not draw a feasible {mode} Morris trajectory")
            for step, row in enumerate(path):
                cases.append(dict(row, mode=mode, trajectory=index + 1, step=step,
                                  case=f"morris_{mode}_{index+1:03d}_{step:02d}"))
    return cases


def elementary_effects(cases, outputs, specs, metrics, seeds):
    """Use matched seeds to estimate each signed effect and its pointwise interval."""
    critical = t.ppf(.975, len(seeds) - 1)
    rows = []
    previous = None
    for case in cases:
        factor = case["changed_factor"]
        if factor:
            _, (low, high), _ = specs[factor]
            step = (case[factor] - previous[factor]) / (high - low)
            paired = (outputs[case["case"]] - outputs[previous["case"]]) / step
            for metric, effect, sd in zip(metrics, paired.mean(axis=0), paired.std(axis=0, ddof=1)):
                half = critical * sd / np.sqrt(len(seeds))
                rows.append(dict(mode=case["mode"], trajectory=case["trajectory"], factor=factor,
                                 metric=metric, earlier_case=previous["case"], later_case=case["case"],
                                 value_before=previous[factor], value_after=case[factor],
                                 scaled_step=step, effect=effect, ci_low=effect-half, ci_high=effect+half))
        previous = case
    return pd.DataFrame(rows)


def summarise(effects, specs, margins):
    rows = []
    for (mode, metric, factor), group in effects.groupby(["mode", "metric", "factor"], sort=False):
        _, (low, high), _ = specs[factor]
        span = group[["value_before", "value_after"]].to_numpy()
        covers_range = bool(np.isclose(span.min(), low) and np.isclose(span.max(), high))
        max_ci = float(group[["ci_low", "ci_high"]].abs().to_numpy().max())
        margin = margins[metric]
        rows.append(dict(mode=mode, metric=metric, factor=factor, mu=group.effect.mean(),
                         mu_star=group.effect.abs().mean(), sigma=group.effect.std(ddof=1),
                         largest_absolute_ci_endpoint=max_ci, margin=margin,
                         covers_range=covers_range, trajectories=len(group),
                         retain_here=not covers_range or max_ci >= margin))
    table = pd.DataFrame(rows)
    table["retain_in_design"] = table.groupby("factor").retain_here.transform("any")
    return table



def read_selection(path, design_sha, model_sha, active, specs):
    """Accept a screen that finished for the same inputs and model snapshot."""
    selection = json.loads(path.read_bytes())
    if (selection.get("method") != METHOD or selection.get("design_sha256") != design_sha
            or selection.get("model_sha256") != model_sha or selection.get("active") != active
            or selection.get("bounds") != {name: list(spec[1]) for name, spec in specs.items()}
            or selection.get("metrics") != list(METRIC_LABELS)):
        raise ValueError("The selection is for a different design. Use the new Morris selection.json.")
    summary = path.with_name("morris_summary.csv")
    if hashlib.sha256(summary.read_bytes()).hexdigest() != selection["summary_sha256"]:
        raise ValueError("The Morris summary changed after screening.")
    report = pd.read_csv(summary)
    retained = set(report.loc[report.retain_in_design, "factor"])
    if retained != set(selection["retained"]):
        raise ValueError("The retained inputs disagree with the Morris summary.")
    return selection, report


def run_cli(arguments, runner):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=10, help="Trajectories per concept")
    parser.add_argument("--seeds", type=int, default=10, help="Matched replications per point")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run", action="store_true", help="Execute screening; default is preview")
    args = parser.parse_args(arguments)
    if args.trajectories < 2 or not 2 <= args.seeds <= 100 or args.workers < 1:
        parser.error("Use at least two trajectories, 2–100 seeds and at least one worker.")
    margins = MARGINS.copy()

    raw_design = (runner.BASE / "analysis/design.json").read_bytes()
    design = json.loads(raw_design)
    specs, integers, active = candidate_specs(design)
    sampling_seed = design["global_sampling"]["seed"]
    seeds = design["seeds"]["sensitivity"][:args.seeds]
    metrics = list(METRIC_LABELS)
    cases = sample_trajectories(specs, integers, active, args.trajectories, sampling_seed)
    identity = dict(method=METHOD, active=active, sampling_seed=sampling_seed,
                    bounds={name: spec[1] for name, spec in specs.items()}, metrics=metrics,
                    design_sha256=hashlib.sha256(raw_design).hexdigest(),
                    model_sha256=model_digest(runner.ROOT / "model/src"))
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    root = runner.ROOT / "morris" / identifier
    # Reuse completed seeds shared by both sampling budgets.
    budget = f"t{args.trajectories}_s{args.seeds}"
    if margins != MARGINS:
        digest = hashlib.sha256(json.dumps(margins, sort_keys=True).encode()).hexdigest()[:8]
        budget += f"_m{digest}"
    directory = root / budget
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_run(root):
        plan = dict(identity, trajectories=args.trajectories, replication_seeds=seeds,
                    points=len(cases), simulations=len(cases)*len(seeds), margins=margins)
        runner.write_json(directory / "plan.json", plan)
        pd.DataFrame(cases).to_csv(directory / "trajectories.csv", index=False)
        print(f"Morris: {len(cases)} model settings, {len(seeds)} matched seeds, "
              f"{plan['simulations']:,} planned simulations.\n{directory}", flush=True)
        if not args.run:
            return
        study = runner.study
        study.ROOT, study.INPUT = root, root / "inputs"
        (root / "analysis").mkdir(exist_ok=True)
        build, _, _, _ = runner.case_builder(design)
        outputs = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for done, row in enumerate(cases, 1):
                name = row["case"]
                config = build(row)
                futures = [pool.submit(study.run_one, name, config, seed) for seed in seeds]
                records = pd.DataFrame([future.result() for future in futures])
                values = records[metrics].to_numpy(dtype=float)
                if records.seed.tolist() != seeds or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete KPI or seed records: {name}")
                outputs[name] = values
                if done % 10 == 0 or done == len(cases):
                    print(f"Completed Morris settings: {done}/{len(cases)}", flush=True)
        effects = elementary_effects(cases, outputs, specs, metrics, seeds)
        report = summarise(effects, specs, margins)
        effects.to_csv(directory / "elementary_effects.csv", index=False)
        summary_path = directory / "morris_summary.csv"
        report.to_csv(summary_path, index=False)
        retained = [name for name in specs if report.loc[report.factor == name, "retain_in_design"].any()]
        selection = dict(plan, retained=retained,
                         summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
        path = directory / "selection.json"
        runner.write_json(path, selection)
        print(f"Retained {len(retained)}/{len(specs)} inputs.\n{path}", flush=True)
        from .relative_screen import select
        select(path)
