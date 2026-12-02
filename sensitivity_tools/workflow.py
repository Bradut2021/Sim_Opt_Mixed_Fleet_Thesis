"""Prepare study inputs and a snapshot of the simulation code."""
from pathlib import Path
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
os.environ.setdefault('MPLBACKEND','Agg')

INPUT_FILES=('simulation_config.json','airport_h2_loop.xlsx')


def analysis_files(project):
    package = project / 'sensitivity_tools'
    return sorted(path.relative_to(package) for path in package.rglob('*.py'))


def input_sources(project):
    """Snapshot the configured demand inputs as well as the simulator inputs."""
    sources = {name: project/'data/input'/name for name in INPUT_FILES}
    config = json.loads(sources['simulation_config.json'].read_text(encoding='utf-8-sig'))
    for key in ('source_workbook','aircraft_profiles_file','destinations_file'):
        supplied = Path(config['schedule_generation'][key])
        source = supplied if supplied.is_absolute() else project/'data/input'/supplied
        if source.name in sources and source != sources[source.name]:
            raise SystemExit('Input basename collision: '+source.name)
        sources[source.name] = source
    return sources


def dependencies():
    modules=['numpy','pandas','scipy','openpyxl','salabim','matplotlib']
    missing=[name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit('Missing analysis dependencies: '+', '.join(missing)+
            '\nUse this project interpreter to install requirements-analysis.txt.')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_project_snapshot(project,root):
    changes=[]
    for name,source in input_sources(project).items():
        if not source.is_file() or not (root/'inputs'/name).is_file() or digest(source)!=digest(root/'inputs'/name):
            changes.append('data/input/'+name)
    current=project/'src/simopt_airport_operations'
    saved=root/'model/src/simopt_airport_operations'
    names={p.relative_to(current) for p in current.rglob('*.py')}|{p.relative_to(saved) for p in saved.rglob('*.py')}
    for name in names:
        if not (current/name).is_file() or not (saved/name).is_file() or digest(current/name)!=digest(saved/name):
            changes.append('src/simopt_airport_operations/'+str(name))
    old_snapshot = not (root/'analysis/experiment_source/morris_workflow').exists()
    for name in analysis_files(project):
        if old_snapshot and (len(name.parts) > 1 or name.name == '__init__.py'):
            continue
        current=project/'sensitivity_tools'/name
        saved=root/'analysis/experiment_source'/name
        if not saved.is_file() or digest(current)!=digest(saved):
            changes.append('sensitivity_tools/'+str(name))
    if changes:
        raise SystemExit('The current project differs from this saved study:\n  '+'\n  '.join(changes)+
            '\nUse --output-dir data/output/thesis_rtm_final/sensitivity_standalone_new for a fresh study. Existing results are preserved.')


def open_study(project,output_dir=None,per_input=10):
    # Set the study root before importing modules that resolve paths at import time.
    dependencies()
    project=Path(project).resolve()
    root=(output_dir if output_dir is not None else Path('data/output/thesis_rtm_final/sensitivity_standalone'))
    root=(root if root.is_absolute() else project/root).resolve()
    os.environ['RTM_EXPERIMENT_DIR']=str(root)
    os.environ['MPLCONFIGDIR']=str(root/'scratch/matplotlib')
    design=root/'analysis/design.json'
    new=not design.exists()
    if new:
        if root.exists() and any(root.iterdir()):
            raise SystemExit(f'Choose an empty study directory: {root}')
        for folder in ('inputs','analysis','tables','verification','model/src','figures','scratch'):
            (root/folder).mkdir(parents=True,exist_ok=True)
        for name,source in input_sources(project).items():
            if not source.is_file():
                raise SystemExit(f'Missing project input: {source}')
            shutil.copy2(source,root/'inputs'/name)
        shutil.copytree(project/'src/simopt_airport_operations',root/'model/src/simopt_airport_operations',
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
        with ZipFile(root/'model/original-source.zip','w',compression=ZIP_DEFLATED) as archive:
            for file in (project/'src').rglob('*.py'):
                archive.write(file,file.relative_to(project/'src'))
    else:
        existing=json.loads(design.read_text())
        if existing.get('study_version')!='paired_heart_elysian_v1':
            raise SystemExit('This study uses an earlier demand/model version. Choose a new output folder for random missions and fixed fuel phases.')
        sampling=existing.get('global_sampling', {})
        if sampling.get('method') != 'Screened Latin hypercube' or sampling.get('per_input') != per_input:
            raise SystemExit('Study design differs. Use its original --per-input or choose a new --output-dir.')
        check_project_snapshot(project,root)
    engine=importlib.import_module('sensitivity_tools.study')
    if new:
        engine.prepare(per_input=per_input)
        (root/'analysis/experiment_source').mkdir(exist_ok=True)
        for name in analysis_files(project):
            dest = root/'analysis/experiment_source'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(project/'sensitivity_tools'/name, dest)
        hashes=[]
        for folder in ('inputs','model/src'):
            for path in (root/folder).rglob('*'):
                if path.is_file():
                    hashes.append(dict(file=str(path.relative_to(root)),sha256=digest(path)))
        manifest=dict(hashes=hashes,checks=[dict(check='project_snapshot_created',pass_result=True)],
            unit_tests=dict(note='No new unit-test result attached; run project verification after model changes.'),
            packages={p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy','salabim','openpyxl','matplotlib')})
        (root/'verification/verification.json').write_text(json.dumps(manifest,indent=2))
    analysis=importlib.import_module('sensitivity_tools.analyse')
    print(f'Study folder: {root}')
    shares = json.loads((root / "inputs/simulation_config.json").read_text(encoding="utf-8-sig"))["schedule_generation"]["higher_share"]
    print(f'Demand is regenerated per seed from scheduled movements. Baseline: final 18% H2 and 20% electric/hybrid. Higher: retained-market {shares["single_aisle_hydrogen_share"]:.0%} H2 / {shares["regional_electric_based_share"]:.0%} electric-based, plus zero/low-emission growth (battery-electric and hybrid; H2 share of growth 0-0.5 in the sweep and global sample).')
    print('Hydrogen rate sensitivity changes delivery rate, not vehicle driving speed.')
    return root,engine,analysis


def ensure_main(engine,analysis,workers):
    from .precision import ensure
    ensure(engine,analysis,workers)


