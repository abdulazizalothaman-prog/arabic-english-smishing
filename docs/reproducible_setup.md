# Reproducible setup

Run all commands from the repository root. Install Python 3.13.5 and create a virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For Linux, use `python3 -m venv .venv`, then `.venv/bin/python` in place of the Windows executable. The included requirements pin the experiment libraries; they are not a full platform-specific lockfile.

Obtain the authorized private input CSV. Do not publish it. Required columns are `text`, `label`, `source_id`, `pattern`. Exact input SHA-256: `31ef7483dea316f14ba64b7bdb6e6882fb75ae63cd0375f2eae10156d79a4866`.

```powershell
Get-FileHash data/private/apg_arabic_seven_patterns_clean.csv -Algorithm SHA256
.\.venv\Scripts\python.exe src\baseline.py --compare 2>&1 | Tee-Object -FilePath results\baseline.log
.\.venv\Scripts\python.exe tests\run_controls.py 2>&1 | Tee-Object -FilePath results\controls.log
git rev-parse HEAD
```

Expected: 322 rows, 46 sources, 252/28/42 rows (36/4/6 sources), zero source ID overlap; balanced held-out matrix [[35,0],[1,6]], controlled matrix [[7,0],[7,0]]. Unweighted multilingual reference matrix [[35,0],[5,2]]. Timing may differ by hardware and run.

Configuration and environment are recorded in `results/metrics.json`; full predictions, source assignments, error rows and model remain private. `results/controls_metrics.json` and `results/multilingual_controls_results.csv` summarize the controlled tests. FAIL on positive cases is a documented baseline limitation, not a script execution error.

The split uses fixed source-level stratification (10 holdout sources; then 6 test and 4 validation; random_state=42). This code removes the Colab state reuse branch and does not fit TF-IDF outside training. No links are visited and no external inference service is contacted.

Use the specified dependencies to reproduce the baseline.
