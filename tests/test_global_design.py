from sensitivity_tools.morris_workflow.morris_screening import sample_trajectories
from sensitivity_tools.screened_lhs import latin_design


SPECS = {"h2_tractors": (2, (1, 3), "tractors"), "trailers": (4, (2, 6), "trailers"),
         "safety_diameter": (40, (20, 60), "m")}
COUNTS = {"h2_tractors", "trailers"}


def test_morris_changes_one_input_per_step_and_keeps_tractors_supplied():
    active = {"mobile": list(SPECS)}
    rows = sample_trajectories(SPECS, COUNTS, active, 3, 1001)
    assert rows == sample_trajectories(SPECS, COUNTS, active, 3, 1001)
    assert len(rows) == 3 * (1 + len(SPECS))
    for index, row in enumerate(rows):
        assert row["trailers"] >= row["h2_tractors"]
        if row["step"]:
            assert [k for k in SPECS if row[k] != rows[index - 1][k]] == [row["changed_factor"]]


def test_latin_hypercube_stratifies_retained_diameter_and_fixes_other_inputs():
    points = latin_design(SPECS, COUNTS, ["safety_diameter"], 10, 1001)
    assert points.equals(latin_design(SPECS, COUNTS, ["safety_diameter"], 10, 1001))
    strata = ((points.safety_diameter - 20) / 4).astype(int)
    assert sorted(strata) == list(range(10))
    assert points.h2_tractors.eq(2).all() and points.trailers.eq(4).all()
