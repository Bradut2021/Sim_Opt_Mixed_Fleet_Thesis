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


def table(caption, cols, rows, align):
    head = (
        r"\begin{table}[!htbp]\centering\small\caption{"
        + caption
        + r"}\begin{tabular}{@{}"
        + align
        + r"@{}}\hline"
    )
    return "\n".join(
        [
            head,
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
b = pd.read_csv(tables / "hypothesis_results_by_day.csv")
h = b[(b.family == "H4") & (b.day == "2025-09-11")].iloc[0]
parts.append(
    f"On this timetable, assigning a vehicle at arrival changed average mobile-service wait by {h['mean']:+.2f} minutes per visit relative to assignment at service request ({int(h.n)} paired seeds)."
)
parts += [r"\section{Infrastructure performance across sampled settings}"]
parts.append(
    "The following results use the completed local, Morris and Latin hypercube experiments for the same source version as the reference days."
)
d = pd.read_csv(next((design / "global/lhs").glob("*/design_outcomes.csv")))
category = np.select(
    [
        d.mobile_meets_limits & d.fixed_meets_limits,
        d.mobile_meets_limits,
        d.fixed_meets_limits,
    ],
    ["Both pass", "Mobile only", "Fixed only"],
    default="Neither",
)
parts.append(
    "A concept passes when its mean regular departure delay is at most 15 minutes and its mean severe-event count is below one per day. Each design averages 100 replications per concept. The four classes compare both concepts under the same sampled assumptions."
)
strict = {
    c: int(
        ((d[c + "_all_delay_regular"] <= 15) & (d[c + "_all_large_delay"] == 0)).sum()
    )
    for c in ("fixed", "mobile")
}
parts[-1] += (
    f" Fixed servicing met both criteria in {d.fixed_meets_limits.sum()} of {len(d)} settings and mobile in {d.mobile_meets_limits.sum()}. Fixed servicing had lower regular delay in {(d.fixed_all_delay_regular < d.mobile_all_delay_regular).sum()} of {len(d)}. Requiring zero observed severe events as well as mean regular delay of at most 15 minutes gives {strict['fixed']} fixed and {strict['mobile']} mobile settings."
)
parts.append(
    table(
        "Joint classification of sampled designs.",
        ["Class", "Designs", "Share (\\%)"],
        [
            [c, int((category == c).sum()), f"{100 * (category == c).mean():.1f}"]
            for c in ["Both pass", "Mobile only", "Fixed only", "Neither"]
        ],
        "lrr",
    )
)
for concept in ["mobile", "fixed"]:
    d["group"] = np.where(d[concept + "_meets_limits"], "Pass", "Fail")
    factors = (
        [
            ("mobile_chargers", "Mobile chargers"),
            ("h2_tractors", "Hydrogen tractors"),
            ("trailers", "Hydrogen trailers"),
            ("mobile_power", "Mobile power (kW)"),
            ("mobile_capacity", "Mobile capacity (kWh)"),
        ]
        if concept == "mobile"
        else [
            ("fixed_charger_gates", "Fixed charging stands"),
            ("h2_rate", "Hydrogen flow (kg/min)"),
            ("h2_phase_scale", "Hydrogen phase multiplier"),
        ]
    ) + [
        ("saf_trucks", "SAF tractors"),
        ("safety_diameter", "Outer diameter (m)"),
        ("growth_h2_share", "Hydrogen share of growth"),
    ]
    rows = []
    for k, label in factors:
        detail = []
        for g in ["Pass", "Fail"]:
            arr = d.loc[d.group == g, k]
            detail.append(f"{arr.median():.2f}" if len(arr) else "---")
        rows.append([label, *detail])
    parts.append(
        table(
            concept.title()
            + " concept. Median inputs among passing and failing sampled designs. These are descriptive associations across jointly varied inputs.",
            ["Input", "Passing", "Failing"],
            rows,
            "lrr",
        )
    )
    top = d[d.group == "Pass"].nsmallest(1, concept + "_all_delay_regular")
    if len(top):
        t = top.iloc[0]
        config = (
            f"{int(t.mobile_chargers)} mobile chargers at {t.mobile_power / 1000:.2f}~MW and {t.mobile_capacity / 1000:.2f}~MWh each, {int(t.h2_tractors)} hydrogen tractors and {int(t.trailers)} hydrogen trailers"
            if concept == "mobile"
            else f"{int(t.fixed_charger_gates)} equipped stands at {t.fixed_power / 1000:.2f}~MW per stand and a hydrogen delivery rate of {t.h2_rate:.1f}~kg/min"
        )
        parts.append(
            f"The lowest-delay passing {concept} setting, {t.design_id}, used {config}. The SAF fleet had {int(t.saf_trucks)} tractor"
            + ("s" if t.saf_trucks != 1 else "")
            + f". It produced {t[concept + '_all_delay_regular']:.2f} minutes of regular delay and {t[concept + '_all_large_delay']:.2f} severe events per day. Other inputs varied concurrently. This ranking applies to the sampled settings."
        )
cls = d.drop(columns="group").assign(outcome_class=category)
cls.to_csv(out / "classified_designs.csv", index=False)
best_mobile = d.loc[d.mobile_meets_limits].nsmallest(1, "mobile_all_delay_regular")
best_fixed = d.loc[d.fixed_meets_limits].nsmallest(1, "fixed_all_delay_regular")
if len(best_mobile) and len(best_fixed):
    m, f = best_mobile.iloc[0], best_fixed.iloc[0]
    criterion = (
        " and missed the 15-minute criterion" if m.fixed_all_delay_regular > 15 else ""
    )
    parts.append(
        f"At {m.design_id} the fixed concept averaged {m.fixed_all_delay_regular:.2f} minutes of regular delay{criterion}. At {f.design_id} the mobile concept averaged {f.mobile_all_delay_regular:.2f} minutes. The median number of units in a group can fall between two integers because it summarises multiple designs."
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
m = pd.read_csv(
    next((design / "global/morris").glob("**/relative_10pct/morris_summary.csv"))
)
rows = []
for (mode, k), g in m.groupby(["mode", "metric"]):
    best = g.nlargest(1, "mu_star").iloc[0]
    rows.append(
        [
            mode.title(),
            "Regular delay" if k == "all_delay_regular" else "Severe events",
            {
                "h2_tractors": "Hydrogen tractors",
                "h2_rate": "Hydrogen transfer rate",
                "fixed_charger_gates": "Fixed charging stands",
                "mobile_chargers": "Mobile chargers",
            }.get(best.factor, best.factor.replace("_", " ")),
            f"{best.mu_star:.2f}",
        ]
    )
parts.append(
    table(
        "Leading Morris factor by concept and outcome. The elementary-effect magnitude is expressed on each outcome's scale.",
        ["Concept", "Outcome", "Leading factor", r"Magnitude"],
        rows,
        "lllr",
    )
)
parts.append(
    "The design classification describes performance across joint uncertainty. The local interaction grid isolates hydrogen flow and zone size, and the resource-count sweeps vary equipment numbers individually. These experiments answer different operational questions."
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
parts.append(r"\section{Six-day contrasts, gate policy and E9X deployment}")
tables = design / "main/tables"
dayframe = pd.read_csv(tables / "hypothesis_results_by_day.csv")
byday = dayframe.pivot(index="day", columns="family", values="mean")
rows = [
    [pd.to_datetime(day).strftime("%d %b")]
    + [f"{row[k]:.2f}" for k in ("H1 baseline", "H1 intensive", "H2", "H4", "H5")]
    for day, row in byday.iterrows()
]
parts.append(
    table(
        "Paired mean differences in minutes by schedule. H1 is regular delay (fixed minus mobile); H2 is non-hydrogen safety wait with the 50 m zone (fixed minus mobile); H4 is mobile-service wait (arrival minus request allocation); H5 is hydrogen turnaround (fixed minus mobile).",
        ["Date", "H1 baseline", "H1 intensive", "H2", "H4", "H5"],
        rows,
        "lrrrrr",
    )
)
gp = pd.read_csv(tables / "gate_policy_summary.csv").query(
    "metric=='all_delay_regular' and policy!='safety_aware'"
)
rows = [
    [
        x.mode.title(),
        x.policy.replace("_", " "),
        x.n,
        f"{x.paired_change:+.2f}",
        f"[{x.change_ci_low:+.2f}, {x.change_ci_high:+.2f}]",
    ]
    for x in gp.itertuples()
]
parts.append(
    table(
        "Regular delay under alternative stand assignment, relative to the safety-aware policy. The signed difference and paired 95\\% interval are in minutes per visit.",
        ["Concept", "Alternative policy", "Pairs", "Change", "95\\% interval"],
        rows,
        "llrrr",
    )
)
ee = pd.read_csv(tables / "elysian_deployment_effects.csv").query(
    "metric in ['elysian_slots_delay','other_delay','elysian_slots_turnaround']"
)
names = {
    "elysian_slots_delay": "Replaced visits: delay",
    "other_delay": "Other visits: delay",
    "elysian_slots_turnaround": "Replaced visits: turnaround",
}
rows = [
    [
        "Baseline" if x.comparison.startswith("baseline") else "Intensive",
        names[x.metric],
        f"{x.mean:+.2f}",
        f"[{x.ci_low:+.2f}, {x.ci_high:+.2f}]",
    ]
    for x in ee.itertuples()
]
parts.append(
    table(
        "Separate two-visit E9X deployment comparison on the fixed concept. Positive differences indicate longer times with deployment. All differences are in minutes.",
        ["Fleet", "Outcome", "Change", "95\\% interval"],
        rows,
        "llrr",
    )
)
(out / "Appendix_F.tex").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
