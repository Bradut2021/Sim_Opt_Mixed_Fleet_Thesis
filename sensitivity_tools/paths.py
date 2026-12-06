from pathlib import Path
import os

def study_root():
    # Read the study root override before resolving output paths.
    default=Path(__file__).resolve().parents[1]/"data/output/thesis_rtm_final/sensitivity_standalone"
    return Path(os.environ.get("RTM_EXPERIMENT_DIR", str(default))).resolve()
