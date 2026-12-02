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

After the study stages, reference diagnostics and reference figures have finished, run the following command from the repository root in the same PowerShell session.

```powershell
python "Code Appendix F.py" $study "$study/appendix_f"
```

The script reads the completed reference replications, diagnostics, local sensitivity tables, Morris screening and Latin hypercube results. Keep `main/raw_runs` until Appendix F is complete. It uses the matched flight records for the one-, two- and three-tractor comparison.

The `appendix_f` folder under the study contains the chapter source (`Appendix_F.tex`), its two figures (`F_interaction.pdf` and `F_resources.pdf`) and the classified design table (`classified_designs.csv`).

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
