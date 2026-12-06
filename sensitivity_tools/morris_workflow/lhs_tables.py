"""Tabulate paired LHS outcomes and bootstrap PRCC confidence intervals."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

MODES = ("mobile", "fixed")
METRICS = {
    "all_delay_regular": ("Mean departure delay", "min"),
    "all_large_delay": ("Severe disruptions", "per simulated day"),
    "electric_energy_extension": ("Electric energy extension", "min"),
    "hydrogen_turnaround": ("Hydrogen turnaround", "min"),
}
DELAY, DISRUPTIONS = list(METRICS)[:2]
LIMITS = {DELAY: 15, DISRUPTIONS: 1}


def design_id(index):
    return f"D{int(index) + 1:03d}"


def write_design_outcomes(run, mobile, fixed):
    """Write one lookup row per design with both concepts' outcomes."""
    table = pd.read_csv(run / "combinations.csv").set_index("index").loc[mobile.index]
    table["design_id"] = table.index.map(design_id)
    table = table[["design_id", *[column for column in table if column != "design_id"]]]
    for mode, outcomes in zip(MODES, (mobile, fixed)):
        for metric in METRICS:
            table[f"{mode}_{metric}"] = outcomes[metric]
        table[f"{mode}_meets_limits"] = (
            outcomes[DELAY].le(LIMITS[DELAY]) & outcomes[DISRUPTIONS].lt(LIMITS[DISRUPTIONS])
        )
    for metric in (DELAY, DISRUPTIONS):
        table[f"fixed_minus_mobile_{metric}"] = fixed[metric] - mobile[metric]
    table.to_csv(run / "design_outcomes.csv")


def complete_pairs(table):
    parts = [table[table["mode"].eq(mode)].set_index("index") for mode in MODES]
    if any(part.index.has_duplicates for part in parts):
        raise ValueError("The design results contain duplicate scenario indices.")
    return parts[0].align(parts[1], join="inner", axis=0)


def add_prcc_intervals(table, coefficients, active):
    """Resample whole LHS combinations within each concept, retaining the seed-averaged outcomes."""
    from ..screened_lhs import prcc
    rng = np.random.default_rng(20261109)
    result = coefficients.copy()
    result["ci_low"] = np.nan
    result["ci_high"] = np.nan
    result["strong_significant"] = result.prcc.abs().gt(.4) & result.p_value.lt(.05)
    for mode, factors in active.items():
        part = table.loc[table["mode"].eq(mode)].sort_values("index")
        if not factors:
            continue
        draws = rng.integers(0, len(part), size=(1000, len(part)))
        x = part[factors].to_numpy(dtype=float)
        for metric, group in result.loc[result["mode"].eq(mode)].groupby("metric"):
            if not group.prcc.notna().any():
                continue
            y = part[metric].to_numpy(dtype=float)
            boot = np.array([prcc(x[indices], y[indices]) for indices in draws])
            for row in group.itertuples():
                values = boot[:, factors.index(row.factor)]
                valid = values[np.isfinite(values)]
                if np.isfinite(row.prcc) and len(valid):
                    result.loc[row.Index, ["ci_low", "ci_high"]] = np.quantile(valid, [.025, .975])
    return result


def finalise_tables(run):
    """Complete the numerical outputs once both infrastructure concepts have finished."""
    plan = json.loads((run / "plan.json").read_bytes())
    table = pd.read_csv(run / "global_design_results.csv")
    coefficients = pd.read_csv(run / "global_prcc.csv")
    mobile, fixed = complete_pairs(table)
    if len(mobile) != plan["points"] or len(table) != 2 * len(mobile):
        raise ValueError("The completed LHS pairs differ from the planned design.")
    if not {"ci_low", "ci_high", "strong_significant"}.issubset(coefficients):
        coefficients = add_prcc_intervals(table, coefficients, plan["active"])
        with NamedTemporaryFile(mode="w", newline="", encoding="utf8", dir=run,
                                suffix=".csv", delete=False) as temp:
            coefficients.to_csv(temp, index=False)
        Path(temp.name).replace(run / "global_prcc.csv")
    write_design_outcomes(run, mobile, fixed)
