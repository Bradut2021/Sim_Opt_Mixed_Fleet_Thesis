# Reproduce the RTHA thesis results

Run the commands in PowerShell from this folder. Use a supported Python version from `pyproject.toml`; the final study ran on Windows. Activate the project environment first.

```powershell
python -m pip install -e .
python -m pip install -r requirements-analysis.txt
$study = 'data/output/thesis_soc2095_e9x0595'
python thesis_results.py prepare --output-dir $study
python thesis_results.py hypotheses --run --workers 16 --output-dir $study
python thesis_results.py local --run --workers 16 --output-dir $study
python thesis_results.py morris --run --workers 16 --output-dir $study
python thesis_results.py lhs --run --workers 16 --output-dir $study
python thesis_results.py figures --kind paper --output-dir $study
python sensitivity_tools/reference_diagnostics.py "$study/main/raw_runs" "$study/reference_diagnostics"
python reference_figures.py $study
```

The first five study commands generate the design, matched hypothesis comparisons, local sensitivity sweeps, Morris screening and screened Latin hypercube results. Run each command after the preceding command succeeds. Add `--workers N` to a simulation stage to change the number of workers. Use the same study folder throughout. Resuming a stage requires its saved code and inputs to match.

The thesis figures are in `paper_figures` under the study folder. The main numerical tables are in `main/tables`. The joint design results are in `global/lhs`. Aircraft profile delays, vehicle utilisation and hydrogen ground-time tables are in `reference_diagnostics`. The reference figures use the saved flight-level archives. Keep `main/raw_runs` until you have generated the reference figures and Appendix F.

## Reproduce Appendix F

After the study stages and reference diagnostics have finished, run the following command from the repository root in the same PowerShell session.

```powershell
python "Code Appendix F.py" $study "$study/appendix_f"
```

The script writes `Appendix_F.tex`, seven PDF figures and `classified_designs.csv` in `$study/appendix_f`. The chapter covers the six paired reference days, resource use and the hydrogen time budget, local sensitivity, and the designs meeting the operational conditions. Keep the matched flight archives in `main/raw_runs` for the one-, two- and three-tractor comparison.

- `F_interaction.pdf` and `F_resources.pdf` show the hydrogen flow and safety-zone interaction and the resource-count experiments.
- `F_local_hydrogen.pdf`, `F_local_charging.pdf`, `F_local_resources.pdf`, `F_local_planning.pdf` and `F_local_weights.pdf` show all 22 local factor sweeps. Each point is the mean paired change from the reference setting in `main/tables/sweeps_summary.csv`. These figures omit bootstrap intervals.
- The script reads `global/lhs/*/design_outcomes.csv` to report the acceptance counts, median inputs for passing and failing settings, and the three lowest-delay passing designs per concept. Among settings passing both concepts, it identifies the one with the smallest maximum of the two mean regular delays.

## Verify the submission

From this directory, run the following in the same Python environment:

```powershell
python -m pip install -r requirements-verification.txt
python -m pytest -q
```

The 43 executable checks are in `tests/`. The verification appendix is in
`verification/Model_Verification.tex`. The small fixed timetable in
`data/input/test_flight-schedule.csv` is a verification fixture. The study
generates its flight schedules from the supplied airport movement workbook.
Use a fresh output folder for a new reproduction with this version.
