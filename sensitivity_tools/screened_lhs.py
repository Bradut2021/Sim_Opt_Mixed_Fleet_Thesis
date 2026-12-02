"""Paired local screening, constrained Latin hypercube and partial rank correlations."""
from contextlib import contextmanager
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc


MARGINS = {"all_delay_regular": 1., "all_large_delay": 1.,
           "electric_energy_extension": 1., "hydrogen_turnaround": 1.}


def latin_design(specs, integers, retained, per_input, seed):
    if not retained:
        raise ValueError("No inputs retained by the screen.")
    n = per_input * len(retained)
    unit = qmc.LatinHypercube(d=len(retained), seed=seed).random(n)
    points = pd.DataFrame(index=range(n))
    for name, (ref, bounds, _) in specs.items():
        if name not in retained:
            points[name] = ref
            continue
        low, high = bounds
        if name == "trailers" and "h2_tractors" not in retained:
            low = max(low, specs["h2_tractors"][0])
        if name == "h2_tractors" and "trailers" not in retained:
            high = min(high, specs["trailers"][0])
        u = unit[:, retained.index(name)]
        if name in integers:
            points[name] = (low + np.floor(u * (high - low + 1))).astype(int)
        else:
            points[name] = low + u * (high - low)
    if {"trailers", "h2_tractors"} <= set(retained):
        # Match the most constrained tractor and trailer counts first.
        rng = np.random.default_rng(seed + 1)
        available = points.trailers.tolist()
        for i in points.h2_tractors.sort_values(ascending=False, kind="stable").index:
            feasible = [j for j, v in enumerate(available) if v >= points.at[i, "h2_tractors"]]
            if not feasible:
                raise ValueError("Tractor and trailer marginal samples have no feasible pairing.")
            points.at[i, "trailers"] = available.pop(rng.choice(feasible))
    return points.rename_axis("index").reset_index()


def prcc(x, y):
    # Remove the other inputs' rank effects before correlating residuals.
    xr = np.column_stack([stats.rankdata(x[:,i]) for i in range(x.shape[1])])
    yr = stats.rankdata(y)
    result=[]
    for i in range(x.shape[1]):
        other=np.column_stack([np.ones(len(y)), np.delete(xr,i,axis=1)])
        rx=xr[:,i]-other@np.linalg.lstsq(other,xr[:,i],rcond=None)[0]
        ry=yr-other@np.linalg.lstsq(other,yr,rcond=None)[0]
        # Return NaN when either residual is constant.
        result.append(float(stats.pearsonr(rx,ry).statistic) if min(rx.std(),ry.std())>1e-12 else float('nan'))
    return np.array(result)


def coefficients(table, active, metrics, analysis):
    try:
        import pingouin as pg
    except ModuleNotFoundError as exc:
        if exc.name != "pingouin":
            raise
        pg = None
    rows = []
    for mode, factors in active.items():
        part = table[table["mode"] == mode]
        for metric in metrics:
            x, y = part[factors].to_numpy(), part[metric].to_numpy()
            residual = analysis.prcc(x, y) if factors else []
            for factor, r in zip(factors, residual):
                controls = [f for f in factors if f != factor]
                p = analysis.partial_p(r, len(part), len(controls))
                backend = "SciPy/NumPy residual ranks"
                if pg is not None and np.isfinite(r) and controls and np.linalg.matrix_rank(
                        part[factors + [metric]].rank().corr().to_numpy()) == len(factors) + 1:
                    result = pg.partial_corr(data=part, x=factor, y=metric, covar=controls,
                                             method="spearman").iloc[0]
                    p_col = "p_val" if "p_val" in result else "p-val"
                    if not np.allclose([r, p], [result["r"], result[p_col]], atol=1e-12, rtol=0):
                        raise ValueError(f"PRCC implementations disagree for {mode}/{metric}/{factor}")
                    r, p = float(result["r"]), float(result[p_col])
                    backend = "pingouin.partial_corr"
                rows.append(dict(mode=mode, metric=metric, factor=factor, prcc=r, p_value=p,
                                 significant=p < .05, n_points=len(part),
                                 replications_per_point=100, backend=backend))
    return pd.DataFrame(rows)


@contextmanager
def exclusive_run(directory, filename="runner.lock"):
    import msvcrt
    with (directory / filename).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


