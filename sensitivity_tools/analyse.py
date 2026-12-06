"""Paired inference and sensitivity summaries for the RTM simulation study."""
from collections import defaultdict
import json
import math
import numpy as np
import pandas as pd
from scipy import stats

from .paths import study_root
ROOT = study_root()
TABLES = ROOT / "tables"
TABLES.mkdir(exist_ok=True)

# Each tuple defines the first case minus its matched comparator.
CONTRASTS = [
    ("H1 intensive", "high_fixed", "high_mobile", "all_delay_regular", -1),
    ("H1 baseline", "baseline_fixed", "baseline_mobile", "all_delay_regular", -1),
    ("H2", "high_safety50_fixed", "high_safety50_mobile", "non_hydrogen_safety_wait", -1),
    ("H4", "high_allocation_arrival", "high_allocation_request", "all_mobile_wait", -1),
    ("H5", "high_fixed", "high_mobile", "hydrogen_turnaround", 1),
]
TREND = ("H3", "high_fixed", "high_mobile", "all_delay_regular", -1)
FAMILY = {"H1 intensive": "H1 intensive", "H1 baseline": "H1 baseline", "H2": "H2", "H3": "H3",
          "H4": "H4", "H5": "H5"}
STATEMENTS = {
    "H1 intensive": "With the intensive 2050 fleet, the fixed configuration (remote H2 at RH1 and 3 MW fixed chargers "
                    "at A1 and A3) reduces the mean departure delay of flights delayed by less than three hours compared "
                    "with fully mobile on-stand servicing.",
    "H1 baseline": "As H1 intensive, with the baseline 2050 fleet.",
    "H2": "With a 50 m outer hydrogen safety-zone diameter, the fixed configuration (remote H2 at RH1 "
          "and fixed chargers) reduces the safety-related waiting of non-hydrogen aircraft compared with fully "
          "mobile on-stand servicing.",
    "H3": "With the intensive 2050 fleet, the reduction in mean departure delay (flights delayed by less than three "
          "hours) of the fixed configuration compared with fully mobile servicing grows with the number of same-day "
          "turnarounds in the source schedule (six 2025 study days).",
    "H4": "Assigning the mobile energy vehicle when the aircraft arrives reduces the mean waiting for mobile energy "
          "service compared with assigning it when the service is requested.",
    "H5": "The fixed configuration increases the mean turnaround time of hydrogen aircraft compared with mobile servicing.",
}
DESCRIPTIVE = [
    ("Fixed - mobile, energy-service extension", "high_fixed", "high_mobile", "electric_energy_extension"),
    ("Heuristic - random gate choice, mobile", "high_mobile", "high_mobile_random", "all_delay_regular"),
    ("Heuristic - random gate choice, fixed", "high_fixed", "high_fixed_random", "all_delay_regular"),
    ("Four - two H2 trailers, H2 mobile waiting", "high_mobile", "high_trailers_2", "hydrogen_mobile_wait"),
    ("Fixed - mobile at the reference diameter, non-H2 safety waiting", "high_fixed", "high_mobile", "non_hydrogen_safety_wait"),
    ("Fixed - mobile, on-time share", "high_fixed", "high_mobile", "all_ontime_share"),
    ("Fixed - mobile, large delays", "high_fixed", "high_mobile", "all_large_delay"),
    ("Fixed - mobile, large delays (baseline fleet)", "baseline_fixed", "baseline_mobile", "all_large_delay"),
    ("Fixed - mobile at 50 m, mean delay (see also the safety-diameter sweep)", "high_safety50_fixed", "high_safety50_mobile", "all_delay_regular"),
    ("Fixed - mobile at 50 m, large delays", "high_safety50_fixed", "high_safety50_mobile", "all_large_delay"),
]


def day_contrasts(suffix):
    """Build the comparison cases for one schedule day."""
    return [(label, a+suffix, b+suffix, metric, direction) for label, a, b, metric, direction in CONTRASTS]


def study_days(design):
    return design.get("days") or [dict(date=design.get("sensitivity_day"), suffix="", sensitivity=True)]


def records():
    return pd.DataFrame([json.loads(path.read_text()) for path in (ROOT / "replications").glob("*/seed*.json")])


def check_paired_inputs(frame,design,seeds):
    """Reject mismatched demand or handling before calculating any inference."""
    checks=[]
    for seed in seeds:
        primary=design['primary_cases']+design.get('day_cases',[])
        for demand in sorted({design['cases'][name]['demand'] for name in primary}):
            required=[name for name in primary if design['cases'][name]['demand']==demand]
            part=frame[(frame.seed==seed)&frame.case.isin(required)]
            matches=(set(required)<=set(part.case) and not part.case.duplicated().any()
                     and part.demand_fingerprint.nunique()==1
                     and part.sampled_handling_fingerprint.nunique()==1)
            checks.append(dict(seed=seed,demand=demand,matching=matches,cases=len(part)))
    # Skip handling equality checks for sweeps that change handling times.
    demand_inputs=('growth_h2_share',)
    sensitivity=[item['case'] for key in ('sweeps','grid','policies','concepts') for item in design.get(key,[])
                 if item.get('factor') not in demand_inputs]
    for seed in design.get('seeds',{}).get('sensitivity',[]):
        part=frame[(frame.seed==seed)&frame.case.isin(sensitivity+['high_mobile'])]
        if part.case.nunique()>1:
            checks.append(dict(seed=seed,demand='sensitivity cases (demand only)',
                               matching=part.demand_fingerprint.nunique()==1,cases=part.case.nunique()))
    for item in design.get('sweeps',[]):
        if item.get('factor') in demand_inputs and item['mode']=='mobile':
            partner=next((other['case'] for other in design['sweeps'] if other['factor']==item['factor']
                          and other['mode']=='fixed' and other['value']==item['value']),None)
            for seed in design.get('seeds',{}).get('sensitivity',[]):
                part=frame[(frame.seed==seed)&frame.case.isin([item['case'],partner])]
                if part.case.nunique()==2:
                    checks.append(dict(seed=seed,demand=f"{item['factor']}={item['value']} (mobile vs fixed)",
                                       matching=part.demand_fingerprint.nunique()==1,cases=2))
    pd.DataFrame(checks).to_csv(TABLES/'common_random_numbers_check.csv',index=False)
    if not all(row['matching'] for row in checks):
        raise RuntimeError('Compared arms used different demand or handling, or a required arm is missing')



def deployment_impacts(frame,design,seeds):
    """Pair fixed E9X with fixed Heart on the same underlying timetable."""
    effects=[]
    checks=[]
    for item in design.get('deployment_comparisons',[]):
        treatment=frame[frame.case==item['treatment']].set_index('seed')
        reference=frame[frame.case==item['reference']].set_index('seed')
        for seed in seeds:
            a,b=treatment.loc[seed],reference.loc[seed]
            same=(a.base_demand_fingerprint==b.base_demand_fingerprint
                  and a.timetable_fingerprint==b.timetable_fingerprint
                  and a.elysian_slots==b.elysian_slots
                  and a.other_handling_fingerprint==b.other_handling_fingerprint)
            checks.append(dict(comparison=item['label'],seed=seed,matching=same))
        if not all(row['matching'] for row in checks):
            raise RuntimeError('E9X deployment changed its base timetable or comparison cohort')
        for metric in item['metrics']:
            a=values(frame,item['treatment'],metric,seeds)
            b=values(frame,item['reference'],metric,seeds)
            effects.append(dict(comparison=item['label'],metric=metric,
                treatment=item['treatment'],reference=item['reference'],
                classification='Separate paired deployment effect; not one of the confirmatory hypotheses',
                **mean_ci(a-b)))
    pd.DataFrame(checks).to_csv(TABLES/'elysian_pairing_check.csv',index=False)
    pd.DataFrame(effects).to_csv(TABLES/'elysian_deployment_effects.csv',index=False)


def values(frame, case, metric, seeds):
    # Align scenario records by seed before subtracting.
    part = frame[frame.case == case].set_index("seed")
    return part.loc[seeds, metric].to_numpy(dtype=float)


def contrast(frame, item, seeds):
    label, a, b, metric, direction = item
    x, y = values(frame, a, metric, seeds), values(frame, b, metric, seeds)
    return x, y, x-y


def mean_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.
    half = float(stats.t.ppf(.975, n-1) * sd / math.sqrt(n)) if n > 1 else 0.
    return dict(n=n, mean=mean, sd=sd, ci_low=mean-half, ci_high=mean+half, half_width=half)


def distribution(x):
    x = np.asarray(x, float)
    keys = ("median","q25","q75","minimum","maximum","p95","cv","skew","excess_kurtosis")
    if not len(x) or not np.isfinite(x).all():
        return dict.fromkeys(keys, float("nan"))
    q25, median, q75, p95 = np.quantile(x, [.25, .5, .75, .95])
    varies = len(x) > 2 and np.std(x) > 1e-12
    return dict(median=float(median), q25=float(q25), q75=float(q75), minimum=float(x.min()),
        maximum=float(x.max()), p95=float(p95),
        cv=float(x.std(ddof=1)/abs(x.mean())) if len(x) > 1 and abs(x.mean()) > 1e-12 else float("nan"),
        skew=float(stats.skew(x)) if varies else 0.,
        excess_kurtosis=float(stats.kurtosis(x)) if varies else 0.)


def magnitude(dz):
    size = abs(dz)
    return "negligible" if size < .2 else "small" if size < .5 else "medium" if size < .8 else "large"


def hodges_lehmann(delta):
    """Return the median of the pairwise Walsh averages."""
    delta = np.asarray(delta, float)
    i, j = np.triu_indices(len(delta))
    return float(np.median((delta[i] + delta[j]) / 2))


def partial_p(r, n, controls):
    df = n - 2 - controls
    if not np.isfinite(r) or df < 1:
        return float("nan")
    if abs(r) >= 1:
        return 0.
    return float(2 * stats.t.sf(abs(r) * math.sqrt(df / (1 - r*r)), df))


def safety_regime_comparisons(frame, design):
    """Pair 20/40 m against the larger swept zones, in the fully mobile and fully fixed designs."""
    cases = {(item["mode"], item["value"]): item["case"]
             for item in design["sweeps"] if item["factor"] == "safety_diameter"}
    seeds = design["seeds"]["sensitivity"]
    swept = sorted({value for _, value in cases})
    rows = []
    for lower in (20, 40):
        for upper in [value for value in swept if value > 40]:
            mobile = (values(frame, cases["mobile", upper], "all_delay_regular", seeds)
                      - values(frame, cases["mobile", lower], "all_delay_regular", seeds))
            remote = (values(frame, cases["fixed", upper], "all_delay_regular", seeds)
                      - values(frame, cases["fixed", lower], "all_delay_regular", seeds))
            # Subtract the fixed-zone effect from the mobile-zone effect.
            rows.append(dict(lower_diameter_m=lower, upper_diameter_m=upper,
                metric="all_delay_regular", classification="exploratory paired safety-regime interaction",
                designs="fully mobile against fully fixed",
                mobile_change_min=float(mobile.mean()), remote_change_min=float(remote.mean()),
                **mean_ci(mobile - remote)))
    return pd.DataFrame(rows)


RANKED_METRICS = ("all_delay_regular", "all_large_delay", "electric_energy_extension", "hydrogen_turnaround", "all_cancelled")


def oat_ranking(frame, design, seeds):
    """Calculate the change, swing and slope across each input sweep."""
    rows = []
    sweeps = pd.DataFrame(design["sweeps"])
    for (factor, mode), part in sweeps.groupby(["factor", "mode"], sort=False):
        part = part.sort_values("value")
        low, high = part.iloc[0], part.iloc[-1]
        for metric in RANKED_METRICS:
            base = values(frame, low.baseline_case, metric, seeds)
            means = [float(values(frame, case, metric, seeds).mean()) for case in part.case]
            x = np.repeat(part.value.to_numpy(float), len(seeds))
            y = np.concatenate([values(frame, case, metric, seeds) for case in part.case])
            varies = np.std(y) > 1e-12 and np.std(x) > 1e-12
            fit = stats.linregress(x, y) if varies else None
            change = {}
            for end, item in (("low", low), ("high", high)):
                d = mean_ci(values(frame, item.case, metric, seeds) - base)
                change.update({f"{end}_value": float(item.value), f"{end}_change": d["mean"],
                               f"{end}_ci_low": d["ci_low"], f"{end}_ci_high": d["ci_high"]})
            rows.append(dict(factor=factor, mode=mode, metric=metric, unit=low.get("unit", ""),
                reference_value=float(low.reference) if pd.notna(low.get("reference")) else float("nan"),
                tested_values=" ".join(f"{v:g}" for v in part.value), reference_mean=float(base.mean()),
                **change, swing=max(means) - min(means),
                slope=float(fit.slope) if fit else 0., r_squared=float(fit.rvalue**2) if fit else 0.,
                standardised_slope=float(fit.rvalue) if fit else 0., n_per_value=len(seeds)))
    result = pd.DataFrame(rows)
    return result.sort_values(["mode", "metric", "swing"], ascending=[True, True, False])


def holm(pvalues):
    # Apply Holm's correction in sorted order, then restore the original order.
    p = np.asarray(pvalues)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p))))
    result = np.empty(len(p))
    result[order] = np.minimum(1, corrected)
    return result


def paired_result(item, frame, seeds, rng, data=None):
    x, y, delta = data if data is not None else contrast(frame, item, seeds)
    desc = mean_ci(delta)
    direction = item[4]
    constant = np.std(delta) < 1e-12
    # Handle zero variance before calculating test statistics.
    if constant:
        p_two, p, t_value = float('nan'), float('nan'), float('nan')
        w_p = 1.0 if abs(delta.mean()) < 1e-12 else float('nan')
    else:
        test = stats.ttest_1samp(delta, 0, alternative="two-sided")
        p_two, t_value = float(test.pvalue), float(test.statistic)
        p = float(stats.ttest_1samp(delta, 0, alternative="less" if direction < 0 else "greater").pvalue)
        w_p = float(stats.wilcoxon(delta,zero_method='pratt',alternative='two-sided').pvalue)
    # Resample whole seed pairs.
    bootstrap = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(axis=1)
    # Select the paired test from the skewness and excess kurtosis of the differences.
    shape = distribution(delta)
    normal = bool(not constant and abs(shape["skew"]) <= 2 and abs(shape["excess_kurtosis"]) <= 2)
    sd = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.
    dz = float(delta.mean() / sd) if sd > 1e-12 else float("nan")
    if np.isfinite(dz):
        draws = delta[rng.integers(0, len(delta), (2000, len(delta)))]
        spread = draws.std(axis=1, ddof=1)
        boot_dz = np.where(spread > 1e-12, draws.mean(axis=1) / np.where(spread > 1e-12, spread, 1), np.nan)
        dz_low, dz_high = (float(v) for v in np.nanquantile(boot_dz, [.025, .975]))
    else:
        dz_low = dz_high = float("nan")
    return dict(hypothesis=item[0], family=FAMILY.get(item[0], item[0]), case_a=item[1], case_b=item[2], metric=item[3],
        expected_direction="decrease" if direction < 0 else "increase", mean_a=float(x.mean()), mean_b=float(y.mean()),
        **desc, test_statistic=t_value, degrees_freedom=len(delta)-1,
        p_two_sided=p_two, p_one_sided=p, wilcoxon_two_sided_p=w_p,
        difference_skew=shape["skew"], difference_excess_kurtosis=shape["excess_kurtosis"],
        difference_median=shape["median"], difference_normal=normal,
        test='none (constant difference)' if constant else 'paired t-test' if normal else 'Wilcoxon signed-rank',
        p_value=float('nan') if constant else p_two if normal else w_p,
        test_status='constant_difference_no_t_test' if constant else 'paired_t_normal_approximation',
        bootstrap_ci_low=float(np.quantile(bootstrap,.025)),
        bootstrap_ci_high=float(np.quantile(bootstrap,.975)),
        cohen_dz=dz, cohen_dz_ci_low=dz_low, cohen_dz_ci_high=dz_high,
        cohen_dz_magnitude=magnitude(dz) if np.isfinite(dz) else "not defined",
        hodges_lehmann=hodges_lehmann(delta),
        paired_direction_fraction=float((np.sum(direction*delta>1e-10)+.5*np.sum(abs(delta)<=1e-10))/len(delta)))


def trend_result(frame, design, seeds, rng, alpha):
    """Estimate each seed's fixed-minus-mobile delay slope against daily traffic."""
    days = [day for day in study_days(design) if day.get("turnarounds") is not None]
    if len(days) < 3:
        return None, []
    label, a, b, metric, direction = TREND
    load = np.array([day["turnarounds"] for day in days], dtype=float)
    differences = np.column_stack([values(frame, a+day["suffix"], metric, seeds)
                                   - values(frame, b+day["suffix"], metric, seeds) for day in days])
    centred = load - load.mean()
    slopes = differences @ centred / (centred @ centred)
    row = paired_result(TREND, frame, seeds, rng, data=(slopes, np.zeros_like(slopes), slopes))
    row.update(hypothesis=label, family=FAMILY[label], day="all study days",
               metric=f"slope of {a} - {b} {metric} per same-day turnaround (min)",
               mean_a=float("nan"), mean_b=float("nan"),
               intercept=float((differences.mean(axis=0) - row["mean"]*load).mean()))
    decide_family([row], alpha)
    points = [dict(day=day["date"], turnarounds=int(day["turnarounds"]), **mean_ci(differences[:, i]))
              for i, day in enumerate(days)]
    return row, points


def decide(rows, alpha):
    """Apply Holm's correction across days within each hypothesis."""
    families = defaultdict(list)
    for row in rows:
        families[row.get("family", row["hypothesis"])].append(row)
    for members in families.values():
        decide_family(members, alpha)
    return rows


def decide_family(rows, alpha):
    for row, adjusted in zip(rows, holm([r["p_value"] if np.isfinite(r["p_value"]) else 1. for r in rows])):
        row["p_holm"]=float(adjusted) if np.isfinite(row["p_value"]) else float("nan")
        opposite=(row["ci_low"]>0 if row["expected_direction"]=="decrease" else row["ci_high"]<0)
        agrees=(row["mean"]<0 if row["expected_direction"]=="decrease" else row["mean"]>0)
        row["conclusion"]=("Deterministic difference; no t-test" if row['test_status'].startswith('constant') and abs(row['mean'])>1e-12
            else "Supported" if adjusted<alpha and agrees
            else "Opposite direction observed" if opposite else "Not established")
    return rows


def analyse(*, include_local):
    design=json.loads((ROOT/"analysis/design.json").read_text())
    frame=records()
    # Include only seeds from the sequential replication plan.
    main=design["seeds"]["main"]
    check_paired_inputs(frame,design,main)
    deployment_impacts(frame,design,main)
    rng=np.random.default_rng(20261109)
    days=study_days(design)
    by_day=[]
    for day in days:
        for item in day_contrasts(day["suffix"]):
            row=paired_result(item,frame,main,rng)
            row["hypothesis"]=item[0]
            row["family"]=FAMILY[item[0]]
            row["day"]=day["date"]
            by_day.append(row)
    decide(by_day,design['alpha'])
    pd.DataFrame(by_day).to_csv(TABLES/"hypothesis_results_by_day.csv",index=False)
    rows=[row for row in by_day if row["day"]==days[0]["date"]]
    summary=[]
    for label,*_ in CONTRASTS:
        part=[row for row in by_day if row["hypothesis"]==label]
        supported=sum(row["conclusion"]=="Supported" for row in part)
        opposite=sum(row["conclusion"]=="Opposite direction observed" for row in part)
        summary.append(dict(hypothesis=label,family=FAMILY[label],statement=STATEMENTS[label],days=len(part),
            days_supported=supported,days_opposite=opposite,
            conclusion=("Holds on every study day" if supported==len(part)
                        else f"Holds on {supported} of {len(part)} days" if supported
                        else "Not established on any day"),
            mean_effect_range=f"{min(r['mean'] for r in part):+.3g} to {max(r['mean'] for r in part):+.3g}"))
    trend,points=trend_result(frame,design,main,rng,design['alpha'])
    if trend:
        rows.insert(next(i for i,row in enumerate(rows) if row["hypothesis"]=="H2")+1,trend)
        summary.insert(next(i for i,item in enumerate(summary) if item["hypothesis"]=="H2")+1,dict(hypothesis="H3",family="H3",statement=STATEMENTS["H3"],days=len(points),
            days_supported=float("nan"),days_opposite=float("nan"),
            conclusion=("Holds: the advantage grows with traffic" if trend["conclusion"]=="Supported"
                        else "Opposite: the advantage shrinks with traffic" if trend["conclusion"]=="Opposite direction observed"
                        else "Not established"),
            mean_effect_range=f"{trend['mean']:+.3g} min per turnaround"))
        pd.DataFrame(points).to_csv(TABLES/"hypothesis_trend.csv",index=False)
    pd.DataFrame(summary).to_csv(TABLES/"hypothesis_summary.csv",index=False)
    pd.DataFrame(rows).to_csv(TABLES/"hypothesis_results.csv",index=False)
    descriptive=[]
    for day in days:
        for label,a,b,metric in DESCRIPTIVE:
            x=values(frame,a+day["suffix"],metric,main)
            y=values(frame,b+day["suffix"],metric,main)
            descriptive.append(dict(comparison=label,day=day["date"],case_a=a+day["suffix"],case_b=b+day["suffix"],
                metric=metric,mean_a=float(x.mean()),mean_b=float(y.mean()),**mean_ci(x-y)))
    pd.DataFrame(descriptive).to_csv(TABLES/"descriptive_comparisons.csv",index=False)
    summaries=[]
    metrics=["all_delay","all_delay_regular","all_large_delay","all_ontime_share","all_delay_p95","hydrogen_delay","hydrogen_turnaround","non_hydrogen_safety_wait",
             "electric_energy_extension","electric_gate_wait","hydrogen_mobile_wait","all_mobile_wait",
             "departures_after_2100","all_cancelled","hydrogen_cancelled","electric_cancelled",
             "saf_cancelled","hydrogen_delivered_kg","electric_delivered_kwh"]
    for name in design["primary_cases"]+design["deployment_cases"]+design.get("day_cases",[]):
        for metric in metrics:
            observed=values(frame,name,metric,main)
            summaries.append(dict(case=name,metric=metric,**mean_ci(observed),**distribution(observed)))
    pd.DataFrame(summaries).to_csv(TABLES/"case_summaries.csv",index=False)
    frame.to_csv(TABLES/"replication_metrics.csv",index=False)
    if not include_local:
        print(pd.DataFrame(rows)[["hypothesis","mean","ci_low","ci_high","p_holm","conclusion"]].to_string(index=False))
        return
    seeds=design["seeds"]["sensitivity"]
    oat_ranking(frame,design,seeds).to_csv(TABLES/"sensitivity_ranking.csv",index=False)
    # Pair each sweep point with its reference on the same seeds.
    for category in ("sweeps","grid","concepts"):
        result=[]
        for item in design.get(category,[]):
            for metric in ("all_delay","all_delay_regular","all_large_delay","hydrogen_turnaround","hydrogen_mobile_wait","non_hydrogen_safety_wait",
                           "electric_energy_extension","electric_gate_wait","departures_after_2100",
                           "all_cancelled"):
                x=values(frame,item["case"],metric,seeds)
                base=values(frame,item.get("baseline_case", "high_"+item["mode"]),metric,seeds)
                delta=mean_ci(x-base)
                result.append(dict(**item,metric=metric,**mean_ci(x),
                    paired_change=delta["mean"],change_ci_low=delta["ci_low"],change_ci_high=delta["ci_high"]))
        pd.DataFrame(result).to_csv(TABLES/f"{category}_summary.csv",index=False)
    rules=[]
    for item in design.get("policies",[]):
        for metric in ("all_delay","all_delay_regular","all_large_delay","all_gate_wait","non_hydrogen_safety_wait","electric_gate_wait","hydrogen_turnaround",
                       "all_cancelled"):
            x=values(frame,item["case"],metric,seeds)
            delta=mean_ci(x-values(frame,item["baseline_case"],metric,seeds))
            rules.append(dict(**item,metric=metric,**mean_ci(x),
                paired_change=delta["mean"],change_ci_low=delta["ci_low"],change_ci_high=delta["ci_high"]))
    pd.DataFrame(rules).to_csv(TABLES/"gate_policy_summary.csv",index=False)
    partners={"all_delay_regular":"high_fixed","all_large_delay":"high_fixed","electric_energy_extension":"high_fixed",
              "hydrogen_turnaround":"high_fixed"}
    counts=[]
    for item in design["sweeps"]:
        if item["factor"] not in ("mobile_chargers","h2_tractors","saf_trucks") or item["mode"]!="mobile":
            continue
        for metric,partner in partners.items():
            mobile=values(frame,item["case"],metric,seeds)
            fixed=values(frame,partner,metric,seeds)
            delta=mean_ci(fixed-mobile)
            counts.append(dict(factor=item["factor"],count=item["value"],metric=metric,fixed_case=partner,
                mobile_mean=float(mobile.mean()),fixed_mean=float(fixed.mean()),
                fixed_minus_mobile=delta["mean"],ci_low=delta["ci_low"],ci_high=delta["ci_high"],n=delta["n"]))
    pd.DataFrame(counts).to_csv(TABLES/"resource_count_effects.csv",index=False)
    diameters={(item["mode"],item["value"]):item["case"] for item in design["sweeps"] if item["factor"]=="safety_diameter"}
    zone=[]
    for value in sorted({key[1] for key in diameters}):
        for metric in ("non_hydrogen_safety_wait","hydrogen_turnaround","all_delay_regular","all_large_delay"):
            on_stand=values(frame,diameters["mobile",value],metric,seeds)
            remote=values(frame,diameters["fixed",value],metric,seeds)
            delta=mean_ci(remote-on_stand)
            zone.append(dict(outer_diameter_m=value,metric=metric,on_stand_mean=float(on_stand.mean()),
                remote_mean=float(remote.mean()),remote_minus_on_stand=delta["mean"],
                ci_low=delta["ci_low"],ci_high=delta["ci_high"],n=delta["n"]))
    pd.DataFrame(zone).to_csv(TABLES/"safety_diameter_effects.csv",index=False)
    safety_regime_comparisons(frame, design).to_csv(TABLES/"safety_regime_comparisons.csv", index=False)
