"""Generate Appendix F tables, figures and LaTeX from a completed study."""

import argparse, csv, io, json, statistics, zipfile
from collections import defaultdict
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("study", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
out = args.destination
out.mkdir(parents=True, exist_ok=True)
study = args.study
design = study
tables = study / "main/tables"
diag = study / "reference_diagnostics"
if not diag.is_dir():
    diag = study / "supplementary/reference_diagnostics"
ref = study / "main/replications"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def table(caption, cols, rows, align, label=None, group_header=None):
    head = (
        r"\begin{table}[!htbp]\centering\small\caption{"
        + caption
        + "}"
        + (rf"\label{{{label}}}" if label else "")
        + r"\begin{tabular}{@{}"
        + align
        + r"@{}}\hline"
    )
    return "\n".join(
        [
            head,
            *([group_header] if group_header else []),
            " & ".join(cols) + r"\\ \hline",
            *[" & ".join(map(str, row)) + r"\\" for row in rows],
            r"\hline\end{tabular}\end{table}",
        ]
    )


def figure(file, caption):
    return (
        r"\begin{figure}[!htbp]\centering\includegraphics[width=.96\linewidth]{"
        + file
        + r"}\caption{"
        + caption
        + r"}\end{figure}"
    )


LOCAL_SWEEPS = {
    "hydrogen": ("Hydrogen service and traffic", [
        ("h2_rate", "Transfer rate (kg/min)", "hydrogen_turnaround"),
        ("h2_phase_scale", "Non-transfer phase multiplier", "hydrogen_turnaround"),
        ("safety_diameter", "Outer safety diameter (m)", "non_hydrogen_safety_wait"),
        ("growth_h2_share", "Hydrogen share of added visits (%)", "all_large_delay"),
    ]),
    "charging": ("Charging infrastructure", [
        ("mobile_power", "Mobile charging power (MW)", "electric_energy_extension"),
        ("mobile_capacity", "Usable charger capacity (MWh)", "electric_energy_extension"),
        ("fixed_power", "Fixed charging power (MW)", "electric_energy_extension"),
        ("fixed_charger_gates", "Fixed charging stands", "electric_gate_wait"),
    ]),
    "resources": ("Ground-service fleets", [
        ("mobile_chargers", "Mobile charger count", "all_large_delay"),
        ("h2_tractors", "Hydrogen tractor count", "hydrogen_mobile_wait"),
        ("trailers", "Hydrogen trailer count", "hydrogen_mobile_wait"),
        ("saf_trucks", "SAF tractor count", "all_delay_regular"),
    ]),
    "planning": ("Handling and stand planning", [
        ("handling_shift", "Handling-time shift (min)", "hydrogen_turnaround"),
        ("planning_window", "Planning window (h)", "all_delay_regular"),
        ("gate_buffer", "Stand clearance buffer (min)", "all_delay_regular"),
        ("safety_buffer", "Planning safety margin (min)", "non_hydrogen_safety_wait"),
    ]),
    "weights": ("Stand-assignment score weights", [
        ("weight_gate_wait", "Gate wait weight", "all_delay_regular"),
        ("weight_taxi", "Taxi time weight", "all_delay_regular"),
        ("weight_hydrogen", "Hydrogen safety weight", "all_delay_regular"),
        ("weight_service_road", "Service road weight", "all_delay_regular"),
        ("weight_charger", "Charger preservation weight", "all_delay_regular"),
        ("weight_resource", "Energy-resource delay weight", "all_delay_regular"),
    ]),
}

OUTCOMES = {
    "all_delay_regular": "Regular delay (min)",
    "all_large_delay": "Severe disruptions per day",
    "hydrogen_turnaround": "Hydrogen turnaround (min)",
    "hydrogen_mobile_wait": "Hydrogen mobile-service wait (min)",
    "non_hydrogen_safety_wait": "Non-hydrogen safety wait (min)",
    "electric_gate_wait": "Electric stand wait (min)",
    "electric_energy_extension": "Electric-service extension (min)",
}
UNIT_SCALES = {"growth_h2_share": 100, "mobile_power": .001, "fixed_power": .001,
               "mobile_capacity": .001}


def local_figures(sweeps, destination):
    """Plot the paired mean change at each tested setting."""
    figures = []
    for group, (title, panels) in LOCAL_SWEEPS.items():
        nrows = len(panels) // 2
        fig, axes = plt.subplots(nrows, 2, figsize=(7.1, 1.9 * nrows + .65))
        handles = {}
        for ax, (factor, xlabel, metric) in zip(axes.flat, panels):
            data = sweeps.loc[(sweeps.factor == factor) & (sweeps.metric == metric)]
            expected = {"mobile", "fixed"}
            if factor.startswith("mobile_") or factor in {"h2_tractors", "trailers"}:
                expected = {"mobile"}
            elif factor.startswith("fixed_"):
                expected = {"fixed"}
            if (set(data["mode"]) != expected or data.duplicated(["mode", "value"]).any()
                    or not np.isfinite(data[["value", "paired_change"]]).all().all()):
                raise ValueError(f"Incomplete or duplicated local results for {factor}/{metric}")
            scale = UNIT_SCALES.get(factor, 1)
            for mode, color, marker, style in [
                ("mobile", "#ce4c12", "o", "-"), ("fixed", "#106d86", "s", "--")
            ]:
                series = data.loc[data["mode"] == mode].sort_values("value")
                if series.empty:
                    continue
                line, = ax.plot(series.value * scale, series.paired_change, color=color,
                                marker=marker, linestyle=style, markersize=4, linewidth=1.1,
                                markerfacecolor="white" if mode == "mobile" else color)
                handles[mode.title()] = line
            ticks = np.sort(data.value.unique()) * scale
            labels = [f"{value:.3g}" for value in ticks]
            crowded = np.min(np.diff(ticks)) / np.ptp(ticks) < .07 if len(ticks) > 1 else False
            ax.set_xticks(ticks, labels, rotation=28 if crowded else 0)
            ax.tick_params(labelsize=8)
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_title(OUTCOMES[metric], fontsize=10, fontweight="bold")
            ax.axhline(0, color="0.55", linewidth=.7, zorder=0)
            ax.grid(axis="y", alpha=.18)
        labels = [label for label in ("Mobile", "Fixed") if label in handles]
        fig.legend([handles[label] for label in labels], labels, loc="upper center",
                   ncol=2, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2.2, w_pad=1.6)
        name = f"F_local_{group}.pdf"
        fig.savefig(destination / name, bbox_inches="tight")
        plt.close(fig)
        figures.append(figure(name, f"{title}. Points show mean changes from the reference setting."))
    return figures


def passing_designs(designs, destination):
    """Classify joint settings and rank passing designs within each concept."""
    modes = ("mobile", "fixed")
    passes = {m: designs[f"{m}_meets_limits"] for m in modes}
    mobile, fixed = (passes[m] for m in modes)
    both = mobile & fixed
    classes = np.select([both, mobile, fixed], ["Both pass", "Mobile only", "Fixed only"],
                        default="Neither")
    designs.assign(outcome_class=classes).to_csv(destination / "classified_designs.csv", index=False)
    counts = pd.Series(classes).value_counts()
    text = [
        r"\section{Designs meeting the operational conditions}\label{appf:passing-designs}",
        f"Mean regular delay must be at most 15 minutes and severe or unfinished visits must average "
        f"less than one per day. Of {len(designs)} settings, {mobile.sum()} passed under mobile and "
        f"{fixed.sum()} under fixed. {both.sum()} passed under both, "
        f"{counts.get('Mobile only', 0)} under mobile alone, {counts.get('Fixed only', 0)} under "
        f"fixed alone and {counts.get('Neither', 0)} under neither.",
    ]
    rows = []
    for field, label, scale, digits, applicable in [
        ("growth_h2_share", r"Hydrogen share of added visits (\%)", 100, 1, modes),
        ("h2_rate", "Hydrogen transfer rate (kg/min)", 1, 1, modes),
        ("handling_shift", "Handling duration shift (min)", 1, 1, modes),
        ("mobile_chargers", "Mobile chargers", 1, 1, ("mobile",)),
        ("mobile_power", "Power per mobile charger (MW)", .001, 2, ("mobile",)),
        ("mobile_capacity", "Capacity per mobile charger (MWh)", .001, 2, ("mobile",)),
        ("trailers", "Hydrogen trailers", 1, 1, ("mobile",)),
        ("fixed_charger_gates", "Equipped stands", 1, 1, ("fixed",)),
    ]:
        row = [label]
        for mode in modes:
            for mask in (passes[mode], ~passes[mode]):
                values = designs.loc[mask, field]
                row.append(f"{values.median() * scale:.{digits}f}" if mode in applicable and len(values) else "--")
        rows.append(row)
    headers = ["Input"] + [
        f"{name.title()} ({count})" for mode in modes
        for name, count in (("pass", passes[mode].sum()), ("fail", (~passes[mode]).sum()))
    ]
    text.append(table("Median inputs among passing and failing settings.", headers, rows,
                      "lrrrr", label="tab:appf-pass-medians",
                      group_header=r" & \multicolumn{2}{c}{Mobile} & \multicolumn{2}{c}{Fixed}\\"))
    rows = []
    for mode in modes:
        delay = f"{mode}_all_delay_regular"
        best = designs.loc[passes[mode]].sort_values([delay, "design_id"]).head(3)
        if mode == "mobile" and not best.empty:
            first = best.iloc[0]
            text.append(f"The lowest-delay passing mobile setting, {first.design_id}, used "
                        f"{int(first.h2_tractors)} hydrogen tractors and {int(first.trailers)} "
                        f"hydrogen trailers. Its handling duration shift was {first.handling_shift:.1f} minutes.")
        for _, entry in best.iterrows():
            if mode == "mobile":
                equipment = (f"{int(entry.mobile_chargers)} units, {entry.mobile_power / 1000:.2f} MW, "
                             f"{entry.mobile_capacity / 1000:.2f} MWh")
            else:
                equipment = f"{int(entry.fixed_charger_gates)} stands, {entry.fixed_power / 1000:.2f} MW"
            rows.append([mode.title(), entry.design_id, equipment, f"{entry.h2_rate:.1f}",
                         f"{100 * entry.growth_h2_share:.1f}", f"{entry[delay]:.2f}",
                         f"{entry[f'{mode}_all_large_delay']:.2f}"])
    text.append(table("Lowest-delay passing settings per concept. Flow is in kg/min, hydrogen share "
                      "is a percentage of added visits, delay is in minutes and severe events are per day.",
                      ["Concept", "Setting", "Charging equipment", "Flow", r"H$_2$ share", "Delay", "Severe"],
                      rows, "lllrrrr", label="tab:appf-best-designs"))
    if both.any():
        joint = designs.loc[both].copy()
        joint["worst"] = joint[["mobile_all_delay_regular", "fixed_all_delay_regular"]].max(axis=1)
        best = joint.sort_values(["worst", "design_id"]).iloc[0]
        text.append(f"Among settings passing both concepts, {best.design_id} had the smallest "
                    f"worst-case mean regular delay ({best.mobile_all_delay_regular:.2f} minutes "
                    f"under mobile and {best.fixed_all_delay_regular:.2f} under fixed). Severe or "
                    f"unfinished visits averaged {best.mobile_all_large_delay:.2f} and "
                    f"{best.fixed_all_large_delay:.2f} per day, respectively.")
    return text


def records(case):
    return {
        int(p.stem[4:]): json.loads(p.read_text())
        for p in (ref / case).glob("seed*.json")
        if p.stem[4:].isdigit()
    }


parts = [
    r"\chapter{Supplementary operational results}\label{app:supplementary-results}",
    r"\section{Paired reference days and resource commitments}",
]
days = [
    ("_11mar", "11 Mar"),
    ("_13may", "13 May"),
    ("_09jul", "9 Jul"),
    ("_11jul", "11 Jul"),
    ("", "11 Sep"),
    ("_18sep", "18 Sep"),
]
rows = []
severe_events = {}
for suffix, day in days:
    for arm, title in [("baseline", "Baseline"), ("high", "Intensive")]:
        m, f = [records(arm + "_" + c + suffix) for c in ["mobile", "fixed"]]
        seeds = sorted(m.keys() & f.keys())
        if not seeds or m.keys() != f.keys():
            raise ValueError(f"Incomplete reference comparison for {title} on {day}")
        assert all(
            m[s][k] == f[s][k]
            for s in seeds
            for k in [
                "demand_fingerprint",
                "timetable_fingerprint",
                "sampled_handling_fingerprint",
            ]
        )
        for concept, pool in [("mobile", m), ("fixed", f)]:
            severe_events[day, title, concept] = sum(
                pool[seed]["all_large_delay"] for seed in seeds
            )

        def av(pool, k):
            return np.mean([pool[s][k] for s in seeds])

        rows.append(
            [
                day,
                title,
                len(seeds),
                *[f"{av(pool, 'all_delay_regular'):.2f}" for pool in (m, f)],
                *[f"{100 * av(pool, 'all_ontime_share'):.1f}" for pool in (m, f)],
                *[f"{av(pool, 'all_large_delay'):.2f}" for pool in (m, f)],
            ]
        )
pair_counts = {row[2] for row in rows}
if len(pair_counts) != 1:
    raise ValueError("Reference pairs have different replication counts")
n_ref = pair_counts.pop()
reference_text = f"Each of the twelve comparisons contains {n_ref} matched seeds."
observed = {key: value for key, value in severe_events.items() if value}
if observed == {
    ("11 Sep", "Intensive", "mobile"): 4,
    ("18 Sep", "Intensive", "mobile"): 9,
}:
    reference_text += " The intensive mobile fleet had four severe or unfinished visits on 11 September and nine on 18 September across those replications. All other reference cases recorded zero."
parts.append(
    "The comparison pairs the mobile and fixed outcomes by seed and verifies identical demand, timetable and handling fingerprints. Each entry is a mean over operating days. "
    + reference_text
)
parts.append(
    table(
        "Revised model. M and F denote mobile and fixed. Regular departure delay is in minutes, on-time share in percent and severe events in visits per day.",
        [
            "Date",
            "Fleet",
            "Pairs",
            "Delay M",
            "Delay F",
            "On time M",
            "On time F",
            "Severe M",
            "Severe F",
        ],
        rows,
        "llrrrrrrr",
    )
)
u = pd.read_csv(diag / "resource_utilisation.csv").query("day=='11 Sep'")
u = u.pivot(index=["concept", "resource"], columns="fleet", values="utilization_pct")
names = {
    "saf": "SAF tractor",
    "electric": "Mobile charger",
    "hydrogen": "Hydrogen tractor",
}
parts.append(
    table(
        f"11 September resource utilisation across {n_ref} reference replications, as a percentage of the 09:00--21:00 operating window.",
        ["Concept", "Resource", "Baseline (\\%)", "Intensive (\\%)"],
        [
            [c, names.get(r, r), f"{x.Baseline:.1f}", f"{x.Intensive:.1f}"]
            for (c, r), x in u.iterrows()
        ],
        "llrr",
    )
)
parts.append(
    "Vehicle commitment includes occupied time at the depot, travel, on-stand waiting and energy service. A trailer replenishing after detachment does not occupy its tractor. Port utilisation counts active transfer; RH1 counts the interval from reservation through exit clearance. Spare capacity averaged over the day can coexist with a queue during a cluster of requests."
)
pr = (
    pd.read_csv(diag / "profile_delays.csv")
    .query("level=='Technology'")
    .set_index(["case", "profile"])
)
summary = pd.read_csv(tables / "case_summaries.csv").set_index(["case", "metric"])
rows = [
    [name, *[f"{pr.at[('high_' + c, tech), 'mean']:.2f}" for c in ("mobile", "fixed")]]
    for tech, name in [
        ("Hydrogen", "Hydrogen"),
        ("Conventional", "Conventional SAF"),
        ("Electric", "Heart electric"),
        ("Hybrid-electric", "Heart hybrid"),
    ]
]
rows.extend(
    [
        [
            name,
            *[
                f"{summary.at[('high_' + c, met), 'mean']:.2f}"
                for c in ("mobile", "fixed")
            ],
        ]
        for met, name in [
            ("all_mobile_wait", "Mobile-service wait, all visits"),
            ("hydrogen_turnaround", "Hydrogen turnaround"),
        ]
    ]
)
parts.append(
    table(
        f"Intensive 11 September timetable, {n_ref} matched seeds. The first four rows give mean regular departure delay by aircraft technology. All entries are minutes.",
        ["Measure", "Mobile", "Fixed"],
        rows,
        "lrr",
    )
)
parts.append(r"\section{Operational interaction and resource counts}")
grid = pd.read_csv(design / "main/tables/grid_summary.csv").query(
    "metric=='all_delay_regular'"
)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained", sharey=True)
for ax, (mode, g) in zip(axes, grid.groupby("mode", sort=True)):
    v = g.pivot(index="diameter", columns="rate", values="mean").sort_index(
        ascending=False
    )
    m = ax.imshow(
        v,
        vmin=grid["mean"].min(),
        vmax=grid["mean"].max(),
        cmap="YlGnBu",
        aspect="auto",
    )
    ax.set_xticks(range(len(v.columns)), v.columns)
    ax.set_yticks(range(len(v)), v.index)
    for (i, j), val in np.ndenumerate(v.to_numpy()):
        ax.text(
            j,
            i,
            f"{val:.1f}",
            ha="center",
            va="center",
            color="white" if m.norm(val) > 0.59 else "#132827",
        )
    ax.set_title(mode.title())
    ax.set_xlabel("Hydrogen flow (kg/min)")
axes[0].set_ylabel("Outer safety-zone diameter (m)")
fig.colorbar(m, ax=axes, label="Mean regular delay (min)", shrink=0.86)
fig.savefig(out / "F_interaction.pdf", bbox_inches="tight")
plt.close(fig)
parts.append(
    figure(
        "F_interaction.pdf",
        "Mean regular delay over the tested hydrogen flow and outer safety-zone combinations on the intensive 11 September timetable. Cells show simulated settings. Diameter thresholds change which links are blocked.",
    )
)
z = pd.read_csv(design / "main/tables/resource_count_effects.csv").query(
    "metric=='all_delay_regular'"
)
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True, layout="constrained")
for ax, (k, label) in zip(
    axes,
    [
        ("mobile_chargers", "Mobile chargers"),
        ("h2_tractors", "Hydrogen tractors"),
        ("saf_trucks", "SAF tractors"),
    ],
):
    t = z[z.factor == k].sort_values("count")
    for col, name, color in [
        ("mobile_mean", "Mobile", "#006e69"),
        ("fixed_mean", "Fixed", "#ad5428"),
    ]:
        ax.plot(t["count"], t[col], marker="o", label=name, color=color)
    ax.set_title(label)
    ax.set_xticks(t["count"])
    ax.set_xlabel("Units")
    ax.grid(axis="y", alpha=0.22)
axes[0].set_ylabel("Mean regular delay (min)")
axes[-1].legend(frameon=False)
fig.savefig(out / "F_resources.pdf", bbox_inches="tight")
plt.close(fig)
parts.append(
    figure(
        "F_resources.pdf",
        "One-factor resource-count experiments. The fixed comparator uses the case identified for each row in the study table. Counts vary one resource at a time; lines connect tested integer settings.",
    )
)
CASES = {
    1: "sweep_h2_tractors_mobile_1",
    2: "high_mobile",
    3: "sweep_h2_tractors_mobile_3",
}


def archived_rows(archive, name):
    with archive.open(f"output/{name}.csv") as stream:
        yield from csv.DictReader(
            io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        )


def compare(raw):
    common = set.intersection(
        *[{p.name for p in (raw / case).glob("seed*.zip")} for case in CASES.values()]
    )
    if not common:
        raise ValueError("Missing matched raw archives for the tractor comparison")
    values = {n: defaultdict(list) for n in CASES}
    for seed in sorted(common):
        signatures = []
        for n, case in CASES.items():
            with zipfile.ZipFile(raw / case / seed) as archive:
                all_rows = list(archived_rows(archive, "aircraft_results"))
                signatures.append(
                    [
                        (
                            r["aircraft_id"],
                            r["aircraft_type"],
                            r["eta_min"],
                            r["etd_min"],
                            r["hydrogen_required_kg"],
                        )
                        for r in all_rows
                    ]
                )
                hydrogen = [r for r in all_rows if r["aircraft_type"] == "Hydrogen"]
                regular = [
                    r
                    for r in hydrogen
                    if r["completed"] == "True"
                    and float(r["departure_delay_min"]) < 180
                ]
                v = values[n]
                v["regular_visits_per_day"].append(len(regular))
                v["severe_or_unfinished_per_day"].append(len(hydrogen) - len(regular))
                if regular:
                    v["mean_regular_delay_min"].append(
                        statistics.mean(
                            float(r["departure_delay_min"]) for r in regular
                        )
                    )
                    v["truck_queue_min"].append(
                        statistics.mean(
                            float(r["truck_queue_wait_observed_min"]) for r in regular
                        )
                    )
        if any(s != signatures[0] for s in signatures):
            raise ValueError(f"Unmatched demand for {seed}")
    result = [
        dict(
            tractors=n,
            matched_seeds=len(common),
            **{k: statistics.mean(column) for k, column in v.items()},
        )
        for n, v in values.items()
    ]
    return pd.DataFrame(result)


t = compare(study / "main/raw_runs")
tract = table(
    f"Mobile hydrogen service on the intensive 11 September timetable. The three settings share the same {int(t.matched_seeds.iloc[0])} seeds. Delay and tractor-queue time are averages for completed hydrogen departures with less than 180 minutes of delay.",
    [
        "Tractors",
        "Regular visits/day",
        "Severe visits/day",
        "Delay (min)",
        "Queue (min)",
    ],
    [
        [
            int(x.tractors),
            f"{x.regular_visits_per_day:.2f}",
            f"{x.severe_or_unfinished_per_day:.2f}",
            f"{x.mean_regular_delay_min:.2f}",
            f"{x.truck_queue_min:.2f}",
        ]
        for x in t.itertuples()
    ],
    "rrrrr",
)
bgt = (
    pd.read_csv(diag / "hydrogen_time_budget.csv")
    .query("day=='11 Sep' and fleet=='Intensive'")
    .set_index("concept")
)
budget = table(
    f"Time per regular hydrogen departure on the intensive 11 September timetable, averaged within each seed and then over {n_ref} seeds. The listed components need not sum to departure delay.",
    ["Component (min)", "Mobile", "Fixed"],
    [
        [name, *[f"{bgt.at[c, k]:.2f}" for c in ("Mobile", "Fixed")]]
        for k, name in [
            ("scheduled_ground", "Scheduled ground interval"),
            ("handling", "Handling"),
            (
                "connection_purging_chill_disconnect",
                "Connection, purge, chill and disconnect",
            ),
            ("transfer", "Hydrogen transfer"),
            ("truck_queue", "Tractor queue"),
            ("rh1_queue", "Remote-bay queue"),
            ("remote_taxi", "Remote taxi"),
            ("delay", "Regular departure delay"),
        ]
    ],
    "lrr",
)
parts.extend([tract, budget])
queues = t.set_index("tractors").truck_queue_min
remote = bgt.at["Fixed", "remote_taxi"] + bgt.at["Fixed", "rh1_queue"]
third = (
    "Adding a third produced no further reduction in the matched sample."
    if queues[3] >= queues[2]
    else f"Adding a third reduced it by a further {queues[2] - queues[3]:.1f} minutes."
)
parts.append(
    f"On this timetable the second tractor reduced mean hydrogen tractor-queue time by about {queues[1] - queues[2]:.1f} minutes per regular hydrogen departure. {third} Under fixed servicing, remote taxi and waiting for RH1 accounted for about {remote:.1f} minutes per regular hydrogen departure. These elapsed-time components interact with the scheduled ground interval."
)
parts.append(r"\section{One-at-a-time local sensitivity results}\label{appf:local-detail}")
parts.extend(local_figures(pd.read_csv(tables / "sweeps_summary.csv"), out))
lhs_files = sorted((study / "global/lhs").glob("*/design_outcomes.csv"))
if len(lhs_files) != 1:
    raise ValueError(f"Expected one completed LHS design in {study / 'global/lhs'}, found {len(lhs_files)}")
parts.extend(passing_designs(pd.read_csv(lhs_files[0]), out))
(out / "Appendix_F.tex").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
