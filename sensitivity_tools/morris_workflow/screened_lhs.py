"""Sample a fixed Latin hypercube of the inputs retained by the Morris screen and run it."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..screened_lhs import coefficients, exclusive_run, latin_design


def model_digest(model):
    if not (model / "simopt_airport_operations").is_dir():
        raise FileNotFoundError(model)
    fingerprint = hashlib.sha256()
    for path in sorted(model.rglob("*.py")):
        fingerprint.update(path.relative_to(model).as_posix().encode() + b"\0" + path.read_bytes())
    return fingerprint.hexdigest()


def run_cli(arguments, runner):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-input", type=int, choices=range(10, 21), default=10,
                        metavar="10..20", help="Number of combinations per retained factor")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--run", action="store_true", help="Execute the design; default is preview")
    parser.add_argument("--morris-screen", type=Path, metavar="SELECTION_JSON", required=True,
                        help="Use the retained inputs from a completed Morris screen")
    args = parser.parse_args(arguments)
    if args.workers < 1:
        parser.error("--workers must be positive")
    archive = runner.BASE
    design = json.loads((archive / "analysis/design.json").read_bytes())
    metrics = design["global_sampling"]["metrics"]
    model_sha = model_digest(runner.ROOT / "model/src")
    design_sha = hashlib.sha256((archive / "analysis/design.json").read_bytes()).hexdigest()
    from .morris_screening import candidate_specs, read_selection
    specs, integers, candidates = candidate_specs(design)
    selection, report = read_selection(args.morris_screen, design_sha, model_sha, candidates, specs)
    retained = selection["retained"]
    margins = selection["margins"]
    screen_method = "Morris elementary effects"
    active = {mode: [f for f in factors if f in retained] for mode, factors in candidates.items()}
    seed = design["global_sampling"]["seed"]
    points = latin_design(specs, integers, retained, args.per_input, seed)
    seeds = design["seeds"]["sensitivity"]
    if len(set(seeds)) != 100 or len(seeds) != 100:
        raise ValueError("Expected the 100 distinct local sensitivity seeds.")
    plan = dict(method="LHS with constrained tractor/trailer pairing", screen=screen_method,
                margins=margins, retained=retained, active=active, per_input=args.per_input, points=len(points),
                sampling_seed=seed, replication_seeds=seeds, model_sha256=model_sha,
                design_sha256=design_sha,
                points_sha256=hashlib.sha256(points.to_csv(index=False).encode()).hexdigest())
    if args.morris_screen:
        plan["bounds"] = selection["bounds"]
        plan["screening_metrics"] = selection["metrics"]
        plan["morris_selection_sha256"] = hashlib.sha256(args.morris_screen.read_bytes()).hexdigest()
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    directory = runner.ROOT / "lhs" / signature
    from .lhs_tables import design_id, finalise_tables

    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_run(directory):
        runner.write_json(directory / "plan.json", plan)
        report.to_csv(directory / "screening.csv", index=False)
        points.to_csv(directory / "combinations.csv", index=False)
        print(f"{len(retained)} retained inputs, {len(points)} LHS combinations, "
              f"{len(points) * 2 * len(seeds):,} simulations.\n{directory}", flush=True)
        if not args.run:
            return
        if all((directory / name).is_file() for name in
               ("global_design_results.csv", "global_prcc.csv")):
            print("Using completed LHS result tables.", flush=True)
            finalise_tables(directory)
            return
        study = runner.study
        study.ROOT, study.INPUT = directory, directory / "inputs"
        (directory / "analysis").mkdir(exist_ok=True)
        build, _, _, _ = runner.case_builder(design)
        summary = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for point in points.to_dict("records"):
                for mode in active:
                    case = f"lhs_{mode}_{point['index']:04d}"
                    row = dict(point, case=case, mode=mode)
                    config = build(row)
                    futures = [pool.submit(study.run_one, case, config, s) for s in seeds]
                    records = pd.DataFrame([f.result() for f in futures])
                    if records.seed.tolist() != seeds or not np.isfinite(records[metrics].to_numpy()).all():
                        raise ValueError(f"Incomplete KPI or replication for {case}")
                    summary.append(dict(row, **records[metrics].mean().to_dict()))
                print(f"Completed combination {point['index'] + 1}/{len(points)}", flush=True)
        table = pd.DataFrame(summary)
        table.insert(1, "design_id", table["index"].map(design_id))
        table.to_csv(directory / "global_design_results.csv", index=False)
        coefficients(table, active, metrics, runner.analyse).to_csv(directory / "global_prcc.csv", index=False)
        finalise_tables(directory)
