"""Sequential replication stopping by CV stability or confidence-interval length."""
import json
import math
from dataclasses import dataclass

import pandas as pd
from scipy import stats


@dataclass
class RunningMoments:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value):
        # Update the running variance with Welford's recurrence.
        if not math.isfinite(value):
            raise ValueError('Non-finite replication output')
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    @property
    def sd(self):
        return math.sqrt(max(0.0, self.m2 / (self.n - 1))) if self.n > 1 else float('nan')

    def width(self, alpha=.05):
        # Compare the full confidence interval width with the target.
        return 2 * stats.norm.ppf(1-alpha/2) * self.sd / math.sqrt(self.n)


METHODS = ('sequential_ci_length', 'cv_stabilisation')


def default_plan():
    return dict(method=METHODS[1], alpha=.05, cv_tolerance=.01, cv_window=10,
        minimum_replications=100, default_ci_length_min=2.0,
        metric_ci_lengths_min={'non_hydrogen_safety_wait': .1},
        targets='each primary contrast AND each contributing arm mean; baseline delay means and E9X deployment delay contrasts/arm means also checked',
        sequential_increment=1, safety_limit=2000, status='not_started',
        precision_choice='Precision targets: +/-1 min for operational mean effects; '
                         '+/-3 sec for non-H2 safety waiting.',
        normal_approximation=True, pilot_used=False,
        caveat='Nominal pointwise normal-approximation intervals with data-dependent stopping; '
               'not simultaneous or anytime-valid confidence sequences, and not a power calculation.')


def target_series(analysis, frame, design, seeds):
    series = {}
    for day in design.get('days') or [dict(suffix='')]:
        suffix = day['suffix']
        for label, a, b, metric, direction in analysis.CONTRASTS:
            item = (label, a+suffix, b+suffix, metric, direction)
            x, y, delta = analysis.contrast(frame, item, seeds)
            series['contrast:'+label+suffix] = (metric, delta)
            series['arm:'+a+suffix+':'+metric] = (metric, x)
            series['arm:'+b+suffix+':'+metric] = (metric, y)
    for item in design.get('deployment_comparisons',[]):
        for metric in item['precision_metrics']:
            a=analysis.values(frame,item['treatment'],metric,seeds)
            b=analysis.values(frame,item['reference'],metric,seeds)
            series['deployment:'+item['label']+':'+metric]=(metric,a-b)
            series['arm:'+item['treatment']+':'+metric]=(metric,a)
            series['arm:'+item['reference']+':'+metric]=(metric,b)
    return series


def trace(analysis, design):
    """Replay the saved seeds to reconstruct the precision history."""
    # Replay seeds in order to restore the running statistics.
    plan = design['precision_plan']
    seeds = design['seeds']['main']
    frame = analysis.records()
    rows = []
    for name, (metric, values) in target_series(analysis,frame,design,seeds).items():
        running = RunningMoments()
        length = plan['metric_ci_lengths_min'].get(metric,plan['default_ci_length_min'])
        for seed, value in zip(seeds,values):
            running.update(float(value))
            width = running.width(plan['alpha']) if running.n > 1 else float('nan')
            rows.append(dict(target=name, metric=metric, n=running.n, seed=seed,
                mean=running.mean, sd=running.sd, ci_length=width, required_length=length,
                ci_low=running.mean-width/2, ci_high=running.mean+width/2,
                cv=running.sd/abs(running.mean) if abs(running.mean)>1e-12 else float('nan'),
                satisfies=bool(running.n>=plan['minimum_replications'] and width<length)))
    result = pd.DataFrame(rows)
    result.to_csv(analysis.TABLES/'replication_stopping_trace.csv', index=False)
    final = result[result.n==len(seeds)].copy()
    final['width_ratio'] = final.ci_length/final.required_length
    final.to_csv(analysis.TABLES/'replication_precision_final.csv', index=False)
    cv_stabilisation(result, plan.get('cv_tolerance', .01), plan.get('cv_window', 10)).to_csv(
        analysis.TABLES/'cv_stabilisation.csv', index=False)
    return final


def cv_stabilisation(history, tolerance=.01, window=10):
    """Identify the final sequence of stable coefficients of variation for each output."""
    rows = []
    for name, part in history[history.target.str.startswith('arm:')].groupby('target', sort=False):
        part = part.sort_values('n')
        previous = part.cv.shift()
        change = (part.cv.diff().abs() / previous.abs()).mask(
            part.cv.eq(0) & previous.eq(0), 0.0).to_numpy()
        stable = None
        for index in range(len(part) - 1, 0, -1):
            if not change[index] < tolerance:
                break
            stable = int(part.n.iloc[index])
        total = int(part.n.iloc[-1])
        constant = not part.cv.notna().any()
        rows.append(dict(target=name, metric=part.metric.iloc[0], n=total,
            final_cv=float(part.cv.iloc[-1]), tolerance=tolerance, window=window,
            stable_from_n=stable if stable is not None else float('nan'),
            stable=bool(constant or (stable is not None and total - stable + 1 >= window))))
    return pd.DataFrame(rows)


def ensure(engine, analysis, workers):
    design = json.loads(engine.DESIGN.read_text())
    plan = design['precision_plan']
    saved_method = plan['method']
    method = next((name for name in METHODS if saved_method == name or
                   isinstance(saved_method, str) and saved_method.endswith('_' + name)), None)
    if method != METHODS[1]:
        raise RuntimeError('Only the coefficient-of-variation stopping rule is supported.')
    while True:
        engine.run('main',workers)
        trace(analysis,design)
        n = len(design['seeds']['main'])
        stability = pd.read_csv(analysis.TABLES/'cv_stabilisation.csv')
        waiting = stability[~stability.stable]
        print(f'CV stabilisation: n={n}; scenario outputs with a stable coefficient of variation: '
              f'{int(stability.stable.sum())} of {len(stability)}',flush=True)
        if n >= plan['minimum_replications'] and not len(waiting):
            plan.update(status='precision_reached',main_replications=n,stopping_n=n,
                        limiting_target=str(stability.loc[stability.stable_from_n.fillna(0).idxmax()].target))
            design['primary_replications']=n
            engine.DESIGN.write_text(json.dumps(design,indent=2))
            return
        if n >= plan['safety_limit']:
            plan.update(status='precision_not_reached_at_safety_limit',main_replications=n)
            engine.DESIGN.write_text(json.dumps(design,indent=2))
            raise RuntimeError('Coefficient of variation NOT stable at the run limit; inspect tables/cv_stabilisation.csv.')
        design['seeds']['main'].append(design['seeds']['main'][-1]+1)
        design['primary_replications']=len(design['seeds']['main'])
        plan['status']='running'
        engine.DESIGN.write_text(json.dumps(design,indent=2))

