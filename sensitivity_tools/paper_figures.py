"""Render the nine scientific-paper figures from one study's saved result tables."""

import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

styles = {"mobile": ("#b35b27", "o"), "fixed": ("#14697d", "s")}
orange, blue = styles["mobile"][0], styles["fixed"][0]


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False)


def reference_days(tables, design, out):
    cases = pd.read_csv(tables / "case_summaries.csv").set_index(["case", "metric"])
    days_info = sorted(design["days"], key=lambda day: day["turnarounds"])
    days = [day["suffix"] for day in days_info]
    labels = [
        pd.Timestamp(day["date"]).strftime("%d %b") + "\n" + str(day["turnarounds"])
        for day in days_info
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.62, 2.65), sharey=True)
    for ax, fleet, title in zip(axes, ["baseline", "high"], ["Baseline fleet", "Intensive fleet"]):
        for mode, (color, marker) in styles.items():
            vals = [cases.loc[(fleet + "_" + mode + s, "all_delay_regular")] for s in days]
            y = np.array([v["mean"] for v in vals])
            err = [y - [v.ci_low for v in vals], [v.ci_high for v in vals] - y]
            ax.errorbar(
                np.arange(len(days)) + (-0.08 if mode == "mobile" else 0.08),
                y,
                yerr=err,
                fmt=marker,
                color=color,
                label=mode.title(),
                capsize=2,
                markersize=5,
            )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.23)
        ax.set_xticks(range(len(days)), labels)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("Source day and retained turnarounds")
    axes[0].set_ylabel("Mean regular departure delay (min)")
    legend(fig, axes[0])
    fig.subplots_adjust(top=0.77, bottom=0.22, wspace=0.08)
    save(fig, out, "reference_days")


def paired_day_effects(tables, out):
    tests = pd.read_csv(tables / "hypothesis_results_by_day.csv")
    trend = pd.read_csv(tables / "hypothesis_trend.csv").sort_values("turnarounds")
    row = pd.read_csv(tables / "hypothesis_results.csv").set_index("hypothesis").loc["H3"]
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.1), layout="constrained")
    xs = trend.turnarounds.to_numpy()
    for ax, hyp, title in zip(
        axes,
        ["H1 intensive", "H5"],
        ["Airport-wide regular delay (H3 trend)", "Hydrogen aircraft turnaround (H5)"],
    ):
        z = tests[tests.hypothesis == hyp].set_index("day").loc[trend.day]
        y = z["mean"]
        ax.errorbar(
            xs,
            y,
            yerr=[y - z.bootstrap_ci_low, z.bootstrap_ci_high - y],
            fmt="o",
            ms=4.3,
            c=blue,
            capsize=2,
            zorder=3,
        )
        if hyp == "H1 intensive":
            ax.plot(xs, row.intercept + row["mean"] * xs, "--", color=".35", lw=1.2)
        ax.grid(axis="y", alpha=0.22)
        ax.set_xticks(xs)
        ax.axhline(0, color=".65", lw=0.6)
        ax.set_title(title)
        ax.set_ylabel("Fixed minus mobile (min)")
        ax.set_xlabel("Retained historical turnarounds")
    save(fig, out, "paired_day_effects")


def gate_weights(sweep, out):
    lookup = {
        "weight_gate_wait": "Predicted gate wait",
        "weight_taxi": "Taxi time",
        "weight_hydrogen": "Hydrogen safety",
        "weight_service_road": "Service-road exposure",
        "weight_charger": "Protect charging stands",
        "weight_resource": "Energy-resource delay",
    }
    fig, ax = plt.subplots(figsize=(6.55, 2.05), layout="constrained")
    for mode, colour, marker, offset in [
        ("mobile", orange, "o", -0.12),
        ("fixed", blue, "s", 0.12),
    ]:
        z = (
            sweep[
                (sweep["mode"] == mode) & (sweep.value == 0) & (sweep.metric == "all_delay_regular")
            ]
            .set_index("factor")
            .loc[list(lookup)]
        )
        delta = z.paired_change
        ax.errorbar(
            delta,
            np.arange(len(z)) + offset,
            xerr=[delta - z.change_ci_low, z.change_ci_high - delta],
            fmt=marker,
            color=colour,
            ms=4,
            capsize=2,
            label=mode.title(),
        )
    ax.set_yticks(np.arange(len(lookup)), list(lookup.values()))
    ax.invert_yaxis()
    ax.axvline(0, color=".52", lw=0.8)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Change in mean regular delay when the weight is set to zero (min)")
    ax.legend(frameon=False, loc="lower right", ncols=2)
    save(fig, out, "gate_score_weights")


def local_sensitivity(sweep, out):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.25))
    spec = [
        ("mobile_chargers", "Mobile chargers (units)"),
        ("trailers", "Hydrogen trailers (units)"),
        ("h2_rate", "Hydrogen transfer rate (kg/min)"),
        ("growth_h2_share", "Hydrogen share of added visits (%)"),
    ]
    for ax, (factor, title) in zip(axes.flat, spec):
        for mode, (color, marker) in styles.items():
            sel = sweep[
                (sweep.factor == factor)
                & (sweep.metric == "all_delay_regular")
                & (sweep["mode"] == mode)
            ].sort_values("value")
            if sel.empty:
                continue
            x = sel.value * (100 if factor == "growth_h2_share" else 1)
            ax.plot(x, sel["mean"], marker=marker, ms=4, color=color, lw=1.3, label=mode.title())
            ax.fill_between(x, sel.ci_low, sel.ci_high, color=color, alpha=0.13, linewidth=0)
            ax.set_xticks(x)
        if factor == "growth_h2_share":
            ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.2f}".rstrip("0").rstrip("."))
        if factor == "h2_rate":
            ax.set_xticks([60, 84, 120, 150, 180])
        ax.grid(axis="y", alpha=0.22)
        ax.set_xlabel(title)
    for ax in axes[:, 0]:
        ax.set_ylabel("Regular delay (min)")
    legend(fig, axes[1, 0])
    fig.subplots_adjust(top=0.90, bottom=0.12, hspace=0.50, wspace=0.25)
    save(fig, out, "local_sensitivity")


def elysian(tables, out):
    effects = pd.read_csv(tables / "elysian_deployment_effects.csv").set_index(
        ["comparison", "metric"]
    )
    checks = pd.read_csv(tables / "elysian_pairing_check.csv")
    if not checks.matching.all():
        raise ValueError("Unmatched E9X and Heart replications")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.55, 2.10))
    for ax, metric, title in zip(
        axes, ["delay", "turnaround"], ["Departure delay", "Operational turnaround"]
    ):
        for comp, profile, shift, marker, color in [
            ("baseline_fixed_elysian_vs_heart", "Baseline fleet", -0.14, "o", "#3c526d"),
            ("higher_fixed_elysian_vs_heart", "Intensive fleet", 0.14, "D", "#a85524"),
        ]:
            rows = effects.loc[comp].loc[
                [f"elysian_slots_{metric}", f"other_{metric}", f"all_{metric}"]
            ]

            mean = rows["mean"].to_numpy()
            ax.errorbar(
                mean,
                np.arange(3) + shift,
                xerr=[mean - rows.ci_low, rows.ci_high - mean],
                fmt=marker,
                ms=4.4,
                color=color,
                lw=1.25,
                capsize=2.5,
                label=profile,
            )
        ax.set_title(title, fontsize=9)
        ax.axvline(0, color=".45", lw=0.75)
        ax.grid(axis="x", color=".9")
        ax.set_xlabel("Mean paired change (min)")
    axes[0].set_yticks([0, 1, 2], ["Substituted visits", "Other visits", "All visits"])
    axes[0].set_ylim(2.48, -0.48)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    fig.subplots_adjust(left=0.195, right=0.99, top=0.73, bottom=0.22, wspace=0.18)
    save(fig, out, "elysian_deployment")


def morris_summary(ms, out):
    names = {
        "h2_rate": "Hydrogen transfer rate",
        "growth_h2_share": "Hydrogen share of added visits",
        "h2_phase_scale": "Hydrogen phase duration",
        "safety_diameter": "Outer zone diameter",
        "handling_shift": "Handling time shift",
        "saf_trucks": "SAF tractors",
        "h2_tractors": "Hydrogen tractors",
        "trailers": "Hydrogen trailers",
        "mobile_chargers": "Mobile charger count",
        "mobile_power": "Mobile charger power",
        "mobile_capacity": "Mobile charger capacity",
        "fixed_charger_gates": "Fixed charging stands",
        "fixed_power": "Fixed charger power",
    }
    names = {k: names.get(k, k) for k in dict.fromkeys([*names, *ms.factor]) if k in set(ms.factor)}
    ms["score"] = 100 * ms.mu_star / ms.group_max_mu_star.replace(0, np.nan)
    matrix = ms.pivot(index="factor", columns=["mode", "metric"], values="score").loc[
        list(names),
        [(m, k) for m in ("mobile", "fixed") for k in ("all_delay_regular", "all_large_delay")],
    ]
    retained = ms.pivot(index="factor", columns=["mode", "metric"], values="retain_here").reindex(
        index=matrix.index, columns=matrix.columns
    )
    fig, ax = plt.subplots(figsize=(5.7, 3.25), layout="constrained")
    palette = LinearSegmentedColormap.from_list("teal", ["#fff", "#8bc7c5", "#155c6b"])
    palette.set_bad("#ececec")
    ax.imshow(np.ma.masked_invalid(matrix.values), cmap=palette, vmin=0, vmax=100, aspect="auto")
    for i, k in enumerate(matrix.index):
        for j, v in enumerate(matrix.loc[k]):
            ax.text(
                j,
                i,
                "N/A" if pd.isna(v) else f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if bool(retained.iloc[i, j]) and pd.notna(v) else "normal",
                color="white" if v > 66 else "#242424",
            )
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_xticks(range(4), ["Mobile\ndelay", "Mobile\nsevere", "Fixed\ndelay", "Fixed\nsevere"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(1.5, color="white", lw=2)
    save(fig, out, "morris_screening")


def global_sensitivity(prcc, out):
    factors = {
        "h2_rate": "Hydrogen transfer rate",
        "safety_diameter": "Outer zone diameter",
        "h2_phase_scale": "Hydrogen phase duration scale",
        "handling_shift": "Handling time shift",
        "growth_h2_share": "Hydrogen share of added visits",
        "saf_trucks": "SAF tractors",
        "mobile_power": "Mobile charger power",
        "mobile_capacity": "Mobile charger capacity",
        "mobile_chargers": "Mobile charger count",
        "h2_tractors": "Hydrogen tractors",
        "trailers": "Hydrogen trailers",
        "fixed_charger_gates": "Fixed charging stands",
    }
    factors["fixed_power"] = "Fixed charger power"
    factors = {
        k: factors.get(k, k)
        for k in dict.fromkeys([*factors, *prcc.factor])
        if k in set(prcc.factor)
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.63, 3.70), sharey=True)
    for ax, mode in zip(axes, styles):
        for metric, d, clr, mk, label in [
            ("all_delay_regular", -0.15, "#27446b", "o", "Regular delay"),
            ("all_large_delay", 0.15, "#b35b27", "D", "Severe disruptions"),
        ]:
            z = prcc[(prcc["mode"] == mode) & (prcc.metric == metric)].set_index("factor")
            keys = [(i, k) for i, k in enumerate(factors) if k in z.index]
            pos = np.array([i for i, k in keys])
            rows = z.loc[[k for i, k in keys]]
            if {"ci_low", "ci_high"} <= set(rows):
                ax.hlines(pos + d, rows.ci_low, rows.ci_high, color=clr, lw=0.9)
            ax.errorbar(
                rows.prcc,
                pos + d,
                xerr=None,
                fmt=mk,
                color=clr,
                label=label,
                markersize=3.2,
                lw=0.9,
                capsize=1.4,
            )
        ax.axvline(0, color=".55", lw=0.7)
        ax.set_xlim(-1.04, 1.04)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_title(mode.title() + " concept")
        ax.set_xlabel("Partial rank correlation")
        ax.grid(axis="y", alpha=0.19)
    axes[0].set_yticks(range(len(factors)), list(factors.values()))
    axes[0].invert_yaxis()
    legend(fig, axes[0])
    fig.subplots_adjust(left=0.30, top=0.86, bottom=0.13, wspace=0.12)
    save(fig, out, "global_sensitivity")


def joint_designs(designs, limits, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85), sharex=True, sharey=True)
    for ax, (mode, (color, marker)) in zip(axes, styles.items()):
        x = designs[mode + "_all_delay_regular"]
        y = designs[mode + "_all_large_delay"]
        ax.fill_between(
            [0, limits["mean_delay_min"]],
            0,
            limits["large_delays_per_day"],
            color="#dceee7",
            zorder=0,
        )
        ax.axvline(limits["mean_delay_min"], ls="--", c=".45", lw=0.8)
        ax.axhline(limits["large_delays_per_day"], ls="--", c=".45", lw=0.8)
        ax.scatter(
            x, y, color=color, marker=marker, s=12, alpha=0.67, edgecolors="none", clip_on=False
        )
        ax.set_title(mode.title() + " concept")
        ax.set_xlabel("Mean regular departure delay (min)")
        ax.set_xlim(left=0)
        ax.set_ylim(
            -0.3, max(designs.mobile_all_large_delay.max(), designs.fixed_all_large_delay.max()) + 1
        )
    axes[0].set_ylabel("Mean severe disruptions per day")
    fig.tight_layout()
    save(fig, out, "joint_designs")


def qualifying_conditions(joint, out):
    fig, axes = plt.subplots(
        1, 2, figsize=(6.65, 2.55), sharex=True, sharey=True, layout="constrained"
    )
    for ax, mode, clr in zip(axes, ["mobile", "fixed"], [orange, blue]):
        qualifies = joint[mode + "_meets_limits"]
        for subset, marker, c, size, label in [
            (~qualifies, "o", "#a0a9ac", 13, "Missed a criterion"),
            (qualifies, "D", clr, 35, "Met both criteria"),
        ]:
            dd = joint[subset]
            ax.scatter(
                100 * dd.growth_h2_share,
                dd.h2_rate,
                s=size,
                marker=marker,
                c=c,
                linewidths=0.2,
                edgecolors="white",
                label=label,
                zorder=2,
            )
        ax.axvline(25, c=".48", ls="--", lw=0.8)
        ax.axhline(120, c=".48", ls="--", lw=0.8)
        ax.set_title(mode.title() + f" concept ({qualifies.sum()}/{len(joint)} qualified)")
        ax.set(xlabel="Hydrogen share of added visits (%)")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            ncols=2,
            fontsize=6.7,
            frameon=False,
            handletextpad=0.25,
            columnspacing=0.6,
        )
    axes[0].set_ylabel("Hydrogen transfer rate (kg/min)")
    save(fig, out, "qualifying_conditions")


def _one(paths, description):
    paths = sorted(paths)
    if len(paths) > 1:
        raise ValueError(
            f"Multiple {description} in this study. Select the LHS folder using --lhs-dir."
        )
    return paths[0] if paths else None


def render(study, lhs_dir=None, *, require_all=False):
    """Render the available figures and check completeness when requested."""
    study = Path(study)
    tables = study / "main/tables"
    out = study / "paper_figures"
    design_file = study / "main/analysis/design.json"
    design = json.loads(design_file.read_text()) if design_file.exists() else {}
    missing = []
    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        if (tables / "hypothesis_results_by_day.csv").exists():
            reference_days(tables, design, out)
            paired_day_effects(tables, out)
        else:
            missing.append("hypotheses")
        deployment = study / "e9x_soc10/tables"
        if not (deployment / "elysian_deployment_effects.csv").exists():
            deployment = tables
        if (deployment / "elysian_deployment_effects.csv").exists():
            elysian(deployment, out)
        else:
            missing.append("E9X deployment")
        if (tables / "sweeps_summary.csv").exists():
            sweep = pd.read_csv(tables / "sweeps_summary.csv")
            local_sensitivity(sweep, out)
            gate_weights(sweep, out)
        else:
            missing.append("local sensitivity")
        lhs = (
            Path(lhs_dir)
            if lhs_dir
            else _one(
                (p.parent for p in (study / "global/lhs").glob("*/global_prcc.csv")),
                "completed LHS designs",
            )
        )
        screens = list((study / "global/morris").glob("*/*/relative_10pct/selection.json"))
        if lhs and (lhs / "plan.json").exists():
            sha = json.loads((lhs / "plan.json").read_text()).get("morris_selection_sha256")
            if sha:
                screens = [p for p in screens if hashlib.sha256(p.read_bytes()).hexdigest() == sha]
        screen = _one(screens, "relative Morris screens")
        if screen:
            morris_summary(pd.read_csv(screen.with_name("morris_summary.csv")), out)
        else:
            missing.append("relative Morris screen")
        if lhs and (lhs / "global_prcc.csv").exists():
            global_sensitivity(pd.read_csv(lhs / "global_prcc.csv"), out)
            designs = pd.read_csv(lhs / "design_outcomes.csv")
            if not design:
                design = json.loads((study / "global/analysis/design.json").read_text())
            joint_designs(designs, design["global_sampling"]["acceptable"], out)
            qualifying_conditions(designs, out)
        else:
            missing.append("LHS")
    if require_all and missing:
        raise SystemExit("Paper figures incomplete. Missing results: " + ", ".join(missing))
    if out.exists():
        print("Paper figures:", out)
