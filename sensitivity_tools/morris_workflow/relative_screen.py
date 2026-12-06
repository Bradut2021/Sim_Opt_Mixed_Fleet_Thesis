"""Select factors by their relative Morris effects within each group."""

import csv
import hashlib
import json
import math
from pathlib import Path


METRICS = ["all_delay_regular", "all_large_delay"]
FRACTION = 0.10


def select(source):
    if not source.is_file():
        raise SystemExit(f"Finish the revised Morris run first. Missing: {source}")
    source_bytes = source.read_bytes()
    selection = json.loads(source_bytes)
    if (selection.get("method") != "Constrained Morris elementary effects v2"
            or selection.get("metrics") != METRICS):
        raise SystemExit("Use the selection.json from the revised two-KPI Morris run.")

    summary = source.with_name("morris_summary.csv")
    if hashlib.sha256(summary.read_bytes()).hexdigest() != selection["summary_sha256"]:
        raise SystemExit(f"Morris summary does not match the completed selection: {summary}")
    with summary.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = [name for name in reader.fieldnames if name != "margin"]
    expected = {
        (mode, metric, factor)
        for mode, factors in selection["active"].items()
        for metric in METRICS for factor in factors
    }
    observed = {(row["mode"], row["metric"], row["factor"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise SystemExit("Morris summary is missing rows or contains duplicate rows.")

    maxima = {}
    for row in rows:
        score = float(row["mu_star"])
        if not math.isfinite(score) or score < 0:
            raise SystemExit(f"Invalid Morris score for {row['factor']}.")
        group = row["mode"], row["metric"]
        maxima[group] = max(maxima.get(group, 0.0), score)

    keep = set()
    for row in rows:
        largest = maxima[row["mode"], row["metric"]]
        row["group_max_mu_star"] = largest
        row["relative_cutoff"] = FRACTION * largest
        row["retain_here"] = largest > 0 and float(row["mu_star"]) >= row["relative_cutoff"]
        if row["retain_here"]:
            keep.add(row["factor"])
    for row in rows:
        row["retain_in_design"] = row["factor"] in keep
        row.pop("margin", None)

    directory = source.parent / "relative_10pct"
    directory.mkdir(exist_ok=True)
    report = directory / summary.name
    tmp = report.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields + ["group_max_mu_star", "relative_cutoff"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(report)

    retained = [factor for factor in selection["bounds"] if factor in keep]
    dropped = [factor for factor in selection["bounds"] if factor not in keep]
    output = directory / "selection.json"
    result = dict(selection, retained=retained, margins={},
                  selection_rule={"name": "fraction_of_group_max_mu_star",
                                  "fraction": FRACTION, "groups": ["mode", "metric"]},
                  source_selection_sha256=hashlib.sha256(source_bytes).hexdigest(),
                  summary_sha256=hashlib.sha256(report.read_bytes()).hexdigest())
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(output)

    print(f"Retained {len(retained)}/{len(retained) + len(dropped)} inputs.")
    print("Dropped:", ", ".join(dropped) or "none")
    print(output)
    return output
