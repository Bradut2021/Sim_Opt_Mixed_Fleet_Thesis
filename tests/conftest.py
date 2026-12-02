"""Provide deterministic inputs and isolated simulator runs for tests."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root():
    return ROOT


@pytest.fixture(scope="session")
def reference_config():
    config = json.loads((ROOT / "data/input/simulation_config.json").read_text())
    for key in ("airport_layout", "airport_gates"):
        config["input_files"][key] = str(ROOT / "data/input/airport_h2_loop.xlsx")
    config["input_files"]["flight_schedule"] = str(ROOT / "data/input/test_flight-schedule.csv")
    config["on_stand_trucks"]["print_missions"] = False
    return config


@pytest.fixture
def simulation_config(reference_config):
    return copy.deepcopy(reference_config)


@pytest.fixture(scope="session")
def simulation_run(tmp_path_factory):
    """Run the submitted simulator in an isolated working directory."""
    directory = tmp_path_factory.mktemp("system_runs")

    def run(name, config, scenario="on-stand", policy="safety_aware", *,
            parent=None, seed=42, hash_seed="1", expected_success=True, use_adapter=False):
        work = parent or directory
        work.mkdir(parents=True, exist_ok=True)
        config_file = work / f"{name}.json"
        config_file.write_text(json.dumps(config), encoding="utf-8")
        output = work / name
        args = [sys.executable]
        args += ["-m", "simopt_airport_operations", "--config-file", str(config_file),
                 "--scenario", scenario,
                 "--gate-policy", policy, "--seed", str(seed), "--results-dir", str(output)]
        if not use_adapter:
            args += ["--fs", config["input_files"]["flight_schedule"]]
        environment = dict(os.environ, PYTHONHASHSEED=hash_seed, MPLBACKEND="Agg")
        environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        log_file = work / f"{name}.log"
        with log_file.open("w", encoding="utf-8") as log:
            result = subprocess.run(args, cwd=ROOT, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120)
        if expected_success:
            assert result.returncode == 0, log_file.read_text()[-12000:]
            assert (output / "run_summary.csv").is_file()
            return output
        assert result.returncode != 0, "Invalid input unexpectedly ran successfully"
        return log_file.read_text()

    return run


@pytest.fixture(scope="session")
def runs(reference_config, simulation_run):
    """Use the same timetable and observation window for both concepts and gate policies."""
    config = copy.deepcopy(reference_config)
    config["simulation"]["duration_hours"] = 24
    outputs = {}
    for scenario in ("on-stand", "remote"):
        for policy in ("random", "safety_aware"):
            outputs[scenario, policy] = simulation_run(f"{scenario}_{policy}", config, scenario, policy)
    return outputs
