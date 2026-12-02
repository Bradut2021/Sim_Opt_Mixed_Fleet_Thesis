"""Configure and run a simulated operating day."""

from datetime import datetime, time
from pathlib import Path

import click
import salabim as sim

from simopt_airport_operations import __package_name__, __version__
from simopt_airport_operations.aircraft import AircraftArrivals
from simopt_airport_operations.airport import Airport
from simopt_airport_operations.energy_trucks import FuelTruckFleet
from simopt_airport_operations.gates import GatePlanningClock
from simopt_airport_operations.gate_planning import GatePlanner, POLICIES, parse_gate_planning, prepare_schedule
from simopt_airport_operations.results import ResultRecorder
from .service_policy import configure_service_modes
from .schedule_adapter import generate_to_directory
from .e9x_deployment import AIRCRAFT_MODES
from simopt_airport_operations.utils import (
    finite_quantity,
    get_project_root,
    load_simulation_config,
    parse_electric_charging_settings,
    parse_hydrogen_ground_tasks,
    parse_hydrogen_passenger_by_code,
    parse_handling_code_by_model,
    parse_parallel_handling_by_code,
    parse_parallel_handling_settings,
    resolve_input_file,
)

DEFAULT_CONFIG_FILE = "simulation_config.json"


def convert_to_none(ctx: click.Context, param: click.Parameter, value: str) -> None | str:
    """Convert blank input and the string 'None' to None."""
    if value is None:
        return None

    cleaned_value = value.strip()

    if cleaned_value == "" or cleaned_value.lower() == "none":
        return None

    try:
        resolve_input_file(cleaned_value)
        return cleaned_value

    except FileNotFoundError:
        pass

    file_path = get_project_root() / "data" / "input" / cleaned_value

    raise click.BadParameter(
        f"{click.style('File was not found!', fg='red', bold=True)}\n"
        f"Input file must be placed in {get_project_root()}/data/input/ or"
        "\nthe absolute full path must be parsed.\n"
        "File name must be in <file name>.<extension> format, including the extension "
        "(e.g., flight_schedule.xlsx)."
        f"\nAttempted path: {click.style(file_path, fg='red')}"
    )


def parse_start_time(ctx: click.Context, param: click.Parameter, value: str | None) -> time | None:
    """Parse the simulation start time."""
    if value is None:
        return None

    if isinstance(value, time):
        return value

    if isinstance(value, datetime):
        return value.time()

    try:
        return datetime.strptime(value, "%H:%M").time()

    except ValueError:
        try:
            return datetime.strptime(value, "%H:%M:%S").time()

        except ValueError as error:
            raise click.BadParameter("Time must be in HH:MM or HH:MM:SS format.") from error


@click.command()
@click.version_option(
    version=__version__,
    prog_name=__package_name__,
    message=(
        click.style("%(prog)s", bold=True)
        + " (version"
        + click.style(" %(version)s", fg="cyan")
        + ")"
    ),
)
@click.option(
    "--config-file",
    type=click.STRING,
    default=DEFAULT_CONFIG_FILE,
    show_default=True,
    help="Simulation configuration JSON file.",
)
@click.option(
    "--sim-duration",
    type=click.INT,
    default=None,
    help="Override the simulation duration from the configuration file.",
)
@click.option(
    "--sim-start-time",
    "--sst",
    type=click.STRING,
    default=None,
    callback=parse_start_time,
    help="Start time of the day for the simulation run. Format: HH:MM or HH:MM:SS.",
)
@click.option(
    "--flight-schedule",
    "--fs",
    type=click.STRING,
    callback=convert_to_none,
    default=None,
    help="""
    A flight schedule file to run the simulation. .xlsx and .csv are accepted.
    File must be placed it in the directory `~/<Project's Root>/data/input/` or 
    the full path to the file must be parsed. 
    The argument takes an empty string '', 'None' or omit.
    """,
)
@click.option(
    "--scenario",
    type=click.Choice(["on-stand", "remote"], case_sensitive=False),
    default=None,
    help="Override the energy servicing scenario from the configuration file.",
)
@click.option(
    "--seed", type=click.IntRange(min=0), default=None, help="Reproducible replication seed."
)
@click.option(
    "--results-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="New output folder for this run.",
)
@click.option(
    "--gate-policy",
    type=click.Choice(POLICIES),
    default=None,
    help="Override random/safety_aware four-hour planning or legacy shortest_taxi.",
)
@click.option(
    "--aircraft-mode",
    type=click.Choice(AIRCRAFT_MODES),
    default=None,
    help="Generated demand: matched Heart-only fleet or fixed-only Elysian substitutions.",
)
def run_simulation(
    config_file: str = DEFAULT_CONFIG_FILE,
    sim_duration: int | None = None,
    sim_start_time: time | None = None,
    flight_schedule: str | None = None,
    scenario: str | None = None,
    seed: int | None = None,
    results_dir: Path | None = None,
    gate_policy: str | None = None,
    aircraft_mode: str | None = None,
) -> None:
    """Generate or load a flight schedule, run the simulated day and export its results."""
    config = load_simulation_config(config_file)
    if aircraft_mode is not None:
        if flight_schedule is not None:
            raise click.BadParameter(
                "--aircraft-mode generates demand; replay --fs without this option"
            )
        config.setdefault("schedule_generation", {})["aircraft_mode"] = aircraft_mode

    config["electric_charging"] = parse_electric_charging_settings(config.get("electric_charging"))
    config["gate_assignment"] = parse_gate_planning(config.get("gate_assignment"))
    if gate_policy is not None:
        config["gate_assignment"]["policy"] = gate_policy

    simulation_config = config["simulation"]

    if sim_duration is None:
        sim_duration = int(simulation_config["duration_hours"])

    if sim_start_time is None:
        sim_start_time = parse_start_time(None, None, simulation_config["start_time"])

    explicit_schedule = flight_schedule is not None
    if flight_schedule is None:
        flight_schedule = config["input_files"].get("flight_schedule")

    if scenario is None:
        scenario = simulation_config["scenario"]

    if sim_duration <= 0:
        raise click.BadParameter("Simulation duration must be positive.")

    seed = int(seed if seed is not None else simulation_config.get("random_seed", 42))

    if seed < 0:
        raise click.BadParameter("Seed must be nonnegative.")

    simulation_config.update(
        random_seed=seed,
        scenario=scenario,
        duration_hours=sim_duration,
        start_time=sim_start_time.isoformat(),
    )

    config["input_files"]["flight_schedule"] = flight_schedule

    if results_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        generated = (
            config.get("schedule_generation", {}).get("enabled", False) and not explicit_schedule
        )
        mode = config.get("schedule_generation", {}).get("aircraft_mode", "heart_only")
        mode_label = f"_{mode}" if generated and mode in AIRCRAFT_MODES else ""
        results_dir = (
            get_project_root() / "data" / "output" / f"{scenario}{mode_label}_seed{seed}_{stamp}"
        )

    if results_dir.exists():
        raise click.BadParameter(f"Results directory already exists: {results_dir}")

    generation = config.get("schedule_generation", {})
    generated_demand = generation.get("enabled", False) and not explicit_schedule
    if generated_demand:
        electric_mode = config.get("infrastructure_services", {}).get("electric", scenario)
        flight_schedule, _ = generate_to_directory(
            generation,
            seed,
            results_dir / "demand",
            electric_mode=electric_mode,
            elysian_settings=config.get("elysian_e9x"),
        )
        config["input_files"]["flight_schedule"] = str(flight_schedule)

    sim_start_day = datetime.now().astimezone().date()

    env = sim.Environment(
        trace=False,
        random_seed=seed,
        time_unit="minutes",
        datetime0=datetime.combine(sim_start_day, sim_start_time),
    )

    env.seed = seed

    env.results = ResultRecorder(env, seed=seed, scenario=scenario)

    env.gate_waiting_queue = sim.Queue("Gate waiting queue")

    config["turnaround"]["parallel_handling"] = parse_parallel_handling_settings(
        config["turnaround"].get("parallel_handling")
    )

    config["turnaround"]["parallel_handling_by_code"] = parse_parallel_handling_by_code(
        config["turnaround"].get("parallel_handling_by_code"),
        config["turnaround"]["parallel_handling"],
    )
    config["turnaround"]["handling_code_by_model"] = parse_handling_code_by_model(
        config["turnaround"].get("handling_code_by_model")
    )
    config["turnaround"]["hydrogen_passenger_by_code"] = parse_hydrogen_passenger_by_code(
        config["turnaround"]
    )
    config["turnaround"]["hydrogen_ground_tasks_by_code"] = parse_hydrogen_ground_tasks(
        config["turnaround"]
    )

    config["safety_zones"]["electric_diameter_m"] = 0.0

    env.energy_service_scenario = scenario
    configure_service_modes(env, config)

    env.turnaround_config = config["turnaround"]

    obsolete = {
        "conventional_refueling",
        "hydrogen_refueling",
        "electric_recharging",
        "hybrid_electric_recharging",
        "hybrid_saf_refueling",
    } & set(env.turnaround_config)

    if obsolete:
        raise ValueError(
            f"Remove energy duration distributions {sorted(obsolete)}; use quantities and rates"
        )

    env.electric_charging_config = config["electric_charging"]

    env.constraint_poll_interval = finite_quantity(
        simulation_config["constraint_poll_interval_min"],
        "constraint_poll_interval_min",
        positive=True,
    )

    airport_layout_file = config["input_files"]["airport_layout"]

    env.airport = Airport(
        environment=env,
        airport_gates_file=config["input_files"].get("airport_gates", airport_layout_file),
        airport_layout_file=airport_layout_file,
        safety_zones=config["safety_zones"],
        movement_config=config["airport_movement"],
    )

    env.gates = env.airport.gates

    env.airport.configure_remote(config["remote_service"])

    env.fuel_truck_fleet = FuelTruckFleet.from_config(env, config.get("on_stand_trucks"))

    env.sim_duration = sim_duration * 60

    env.remote_h2_station = sim.Resource("Remote H2 stand", capacity=1, env=env)

    env.start_time = datetime.combine(sim_start_day, sim_start_time)

    if flight_schedule:
        env.scheduled_flights = prepare_schedule(env, flight_schedule)
    else:
        raise click.BadParameter("A flight schedule is required (--fs or schedule generation)")
    env.gate_planner = GatePlanner(
        env, config["gate_assignment"], getattr(env, "scheduled_flights", [])
    )
    if env.gate_planner.enabled:
        GatePlanningClock(planner=env.gate_planner, env=env, priority=-1)

    AircraftArrivals(env=env)

    env.run(till=env.sim_duration)

    input_paths = [resolve_input_file(airport_layout_file)]

    gate_file = config["input_files"].get("airport_gates", airport_layout_file)

    if gate_file != airport_layout_file:
        input_paths.append(resolve_input_file(gate_file))

    if flight_schedule:
        input_paths.append(resolve_input_file(flight_schedule))

    env.results.export(
        results_dir, config=config, input_files=input_paths, precreated_demand=generated_demand
    )

    click.echo(f"Results written to {results_dir}")
