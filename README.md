# Reproduce the RTHA thesis results

Run these commands in PowerShell from the repository root with the project Python environment active. The study launcher uses Windows. The commands below reproduce the revised Code C hydrogen ground-task timings in Appendix B.

```powershell
python -m pip install -e .
python -m pip install -r requirements-analysis.txt
$study = 'data/output/thesis_soc2095_e9x0595_h2_code_c_v2'
python thesis_results.py prepare --output-dir $study
python thesis_results.py hypotheses --run --workers 16 --output-dir $study
python thesis_results.py local --run --workers 16 --output-dir $study
python thesis_results.py morris --run --workers 16 --output-dir $study
python thesis_results.py lhs --run --workers 16 --output-dir $study
python thesis_results.py figures --kind paper --output-dir $study
python sensitivity_tools/reference_diagnostics.py "$study/main/raw_runs" "$study/reference_diagnostics"
python reference_figures.py $study
```

Start this revision in a fresh study folder. The previous study captured the earlier timings in its input snapshots. Run the stages in order, continuing after each succeeds. The LHS stage selects its inputs from the completed Morris screen in the same folder. To resume an interrupted stage, repeat its command with the same folder and inputs. Change `--workers 16` to use a different worker count.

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

The 44 executable checks are in `tests/`, including a regression test for
partial rank correlations in the LHS analysis. The verification appendix is in
`verification/Model_Verification.tex`. The small fixed timetable in
`data/input/test_flight-schedule.csv` is a verification fixture. The study
generates its flight schedules from the supplied airport movement workbook.
Use a fresh output folder for a new reproduction with this version.
