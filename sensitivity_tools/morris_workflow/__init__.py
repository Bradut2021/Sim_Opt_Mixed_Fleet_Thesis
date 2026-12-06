"""Run Morris and screened LHS from a project snapshot."""
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / 'data/output/thesis_rtm_final/global'


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)

def run_stage(stage, arguments, root=DEFAULT_ROOT):
    """Open the study snapshot and dispatch its screening or sensitivity stage."""
    import argparse
    from types import SimpleNamespace
    from . import morris_screening, screened_lhs
    from ..screened_lhs import exclusive_run

    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument('--output-dir', type=Path, default=Path(root))
    args, rest = paths.parse_known_args(arguments)
    fn = morris_screening.run_cli if stage == '--morris' else screened_lhs.run_cli
    if '--help' in rest or '-h' in rest:
        fn(rest, None)
    from ..workflow import open_study
    output = (PROJECT / args.output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_run(output.parent, output.name + '.lock'):
        _, study, analyse = open_study(PROJECT, output)
    def builder(design):
        study.INPUT = output / 'inputs'
        return study.prepare(case_factory=True), None, None, None

    if stage == '--lhs' and not any(arg.split('=')[0]=='--morris-screen' for arg in rest):
        selections = sorted((output/'morris').glob('*/t10_s10/relative_10pct/selection.json'))
        if len(selections) != 1:
            raise SystemExit('Choose the completed screening result with --morris-screen PATH, or complete the default Morris run first.')
        rest.extend(['--morris-screen', str(selections[0])])
    context = SimpleNamespace(BASE=output, ROOT=output, study=study, analyse=analyse,
                              case_builder=builder, write_json=write_json)
    fn(rest, context)
