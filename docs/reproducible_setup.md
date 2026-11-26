# Reproducible Setup

**Baseline:** character-level TF-IDF + Logistic Regression (scikit-learn 1.8.0). The configuration is character n-grams (2, 5), 30,000 maximum features, liblinear solver, C=1.0, L2 default, 1,000 iterations, balanced class weights, and seed 42. Groups are stratified into approximately 70/15/15 train/validation/test. All variants of an original SMS must share a group ID and label. Group-based splitting may change row proportions.

**Repository URL:** Local Git repository supplied with this package. Private GitHub remote URL pending creation by the project owner. Upstream baseline library: https://github.com/scikit-learn/scikit-learn.

**Environment:** The verification run used Python 3.13.5 on Linux x86-64 with scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5, and joblib 1.5.3. CPU only; CUDA and GPU not required. The hardware and platform used for the run are recorded in `evidence/smoke/environment.txt`. Windows 11 is a proposed target, not tested here.

**Dependencies:** `requirements.txt` pins direct dependencies. `requirements-lock.txt` records the baseline dependency versions from the verified environment. Use Python 3.13.5 and install the locked dependencies for reproduction where compatible.

## Installation and execution (Windows PowerShell)

Run from the extracted repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip freeze
.\.venv\Scripts\python.exe src/baseline.py --data data/smoke/smoke.csv --out results/smoke --seed 42
.\.venv\Scripts\python.exe tests/run_acceptance.py --model results/smoke/model.joblib --out results/acceptance.csv
```

## Linux/macOS

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python src/baseline.py --data data/smoke/smoke.csv --out results/smoke --seed 42
.venv/bin/python tests/run_acceptance.py --model results/smoke/model.joblib --out results/acceptance.csv
```

**Expected verification output:** baseline prints 28 training, 6 validation and 6 testing rows and `SUCCESS: metrics, predictions, split manifests, and model saved.` The acceptance script prints each expected and predicted label and returns exit code 1 if any case fails. A failure is meaningful evidence of a model limitation, not necessarily a setup error. Compare actual artifacts with `evidence/smoke/`. Do not claim these synthetic fixtures establish real-world performance.

**Research dataset:** Place a de-identified UTF-8 CSV in `data/private/dataset.csv` with columns `text,label,group_id` (optional `pattern,source,provenance`). Use 0 for legitimate and 1 for phishing; ambiguous spam must be reviewed or excluded. This folder is ignored by Git. Run the following with the virtual-environment Python (activate it first or use its explicit path):

```bash
python src/baseline.py --data data/private/dataset.csv --out results/research_42 --seed 42
```

Use identical saved split CSVs for every comparator and the same hardware, preprocessing condition, and metric definitions. Record the dataset hash, hardware, exact dependency versions and all settings. Use validation for tuning; keep the test set untouched. Repeat with prespecified seeds 43 and 44 if appropriate; share the corresponding partitions across models. Report mean and variability. Keep all related variants grouped, review near-duplicates, and reserve external data for independent testing. Optional `--external` and `--challenge` arguments support independent source and paired obfuscation evaluation; they have not been exercised in this verification run. The challenge must match held-out groups, labels and per-group row counts, and semantic equivalence and row-level pairing must be verified separately.

**Container/VM:** Not required for this baseline. A container or GPU environment may be considered for later models; document it if used. No transformer or Streamlit deployment is included in this repository milestone.
