import numpy as np
import pandas as pd
from scipy import stats

from sensitivity_tools.screened_lhs import coefficients


def test_lhs_coefficients_use_partial_rank_correlation(tmp_path, monkeypatch):
    monkeypatch.setenv("RTM_EXPERIMENT_DIR", str(tmp_path))
    from sensitivity_tools import analyse

    table = pd.DataFrame({
        "mode": ["mobile"] * 8,
        "power": [1, 1, 2, 2, 3, 3, 4, 4],
        "vehicles": [1, 3, 2, 4, 1, 3, 2, 4],
        "delay": [15, 11, 12, 9, 14, 8, 10, 7],
    })
    factors = ["power", "vehicles"]
    result = coefficients(table, {"mobile": factors}, ["delay"], analyse).set_index("factor")

    # The inverse rank-correlation matrix gives an independent partial correlation.
    precision = np.linalg.inv(table[factors + ["delay"]].corr(method="spearman"))
    expected = -precision[:2, 2] / np.sqrt(precision.diagonal()[:2] * precision[2, 2])
    dof = len(table) - 3
    expected_p = 2 * stats.t.sf(abs(expected) * np.sqrt(dof / (1 - expected**2)), dof)
    np.testing.assert_allclose(result.loc[factors, "prcc"], expected)
    np.testing.assert_allclose(result.loc[factors, "p_value"], expected_p)
