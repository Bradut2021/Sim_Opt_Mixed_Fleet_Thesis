"""Prepare the RTM thesis experiments, execute a stage, or render saved results."""
import argparse
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "data/output/thesis_rtm_final"


def figures(args):
    """Render paper figures from completed study tables."""
    study = (PROJECT / args.output_dir).resolve()
    from sensitivity_tools.paper_figures import render
    lhs = (PROJECT / args.lhs_dir).resolve() if args.lhs_dir else None
    render(study, lhs, require_all=True)
    from sensitivity_tools.plots import render_ranking
    render_ranking(study / "main", study / "paper_figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage")
    for name, help_text in [
        ("prepare", "Validate the project and preview both fleet mixes on six days."),
        ("hypotheses", "Test the primary matched comparisons across six schedules."),
        ("local", "Run the paired local sweeps, interaction grid and policy comparisons."),
        ("morris", "Screen inputs and select the union passing the 10% rule."),
        ("lhs", "Run the Morris-screened Latin hypercube and generate PRCCs and figures."),
        ("figures", "Rebuild figures from completed result tables."),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--output-dir", type=Path, default=OUTPUT, help="Parent of the main and global study folders.")
        if name in ("hypotheses", "local", "morris", "lhs"):
            sub.add_argument("--run", action="store_true", help="Execute or resume this stage.")
            sub.add_argument("--workers", type=int, default=6)
        if name == "morris":
            sub.add_argument("--seeds", type=int, default=10)
            sub.add_argument("--trajectories", type=int, default=10)
        if name == "lhs":
            sub.add_argument("--morris-screen", type=Path)
            sub.add_argument("--per-input", type=int, choices=range(10, 21), default=10)
        if name == "figures":
            sub.add_argument("--kind", choices=("paper",), default="paper")
            sub.add_argument("--lhs-dir", type=Path, help="A specific completed LHS result folder.")
    args = parser.parse_args()
    if not args.stage:
        parser.print_help()
        return
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if args.stage == "figures":
        figures(args)
        return
    root = (PROJECT / args.output_dir).resolve()
    if args.stage in ("morris", "lhs"):
        from sensitivity_tools.morris_workflow import run_stage
        options = ["--workers", str(args.workers)]
        if args.run:
            options.append("--run")
        if args.stage == "morris":
            options += ["--trajectories", str(args.trajectories), "--seeds", str(args.seeds)]
        else:
            options += ["--per-input", str(args.per_input)]
            if args.morris_screen:
                options += ["--morris-screen", str(args.morris_screen)]
        run_stage("--" + args.stage, options, root / "global")
        if args.run:
            from sensitivity_tools.paper_figures import render
            render(root)
        return
    from sensitivity_tools.screened_lhs import exclusive_run
    from sensitivity_tools.workflow import ensure_main, open_study
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_run(root, "main.lock"):
        study, engine, analysis = open_study(PROJECT, root / "main")
        if args.stage == "prepare" or not args.run:
            print("Timetables and experiment design are ready. No simulations launched.")
            print("Fleet previews:", study / "inputs")
            return
        ensure_main(engine, analysis, args.workers)
        if args.stage == "local":
            engine.run("sensitivity", args.workers)
            analysis.analyse(include_local=True)
            from sensitivity_tools.plots import render_ranking
            render_ranking(study, root / "paper_figures")
        else:
            analysis.analyse(include_local=False)
        from sensitivity_tools.paper_figures import render
        render(root)
        print("Tables:", study / "tables")
        print("Figures:", root / "paper_figures")


if __name__ == "__main__":
    main()

