# Robust Arabic-English Smishing Detection

A machine learning project for detecting SMS phishing in Arabic, English, Saudi dialect and code-mixed messages.

## Baseline

Word-level TF-IDF (1–2 grams, 10,000 features) with balanced Logistic Regression (L2, C=1, lbfgs, 1,000 iterations, seed 42). The decision threshold is 0.50. Data are split by source message to keep language variants together.

## Dataset

322 messages from 46 source texts (245 legitimate, 77 phishing), across seven language conditions. The dataset is not distributed in this public package; permissions remain unverified. See [dataset documentation](docs/dataset_documentation.md).

## Installation

Python 3.13.5 is the recorded experiment version. From the repository root (Windows PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place your authorized CSV at `data/private/apg_arabic_seven_patterns_clean.csv`.

## Usage

```powershell
.\.venv\Scripts\python.exe src\baseline.py --compare
.\.venv\Scripts\python.exe tests\run_controls.py
```

`--compare` also evaluates the unweighted multilingual reference on the same split. Omit it to train only the balanced baseline. Outputs are saved locally to `models/` and `results/`. See [reproduction instructions](docs/reproducible_setup.md).

## Results

| Metric | Held-out test | Multilingual controls |
|---|---:|---:|
| Messages | 42 | 14 |
| Accuracy | 97.62% | 50.00% |
| Phishing precision | 100.00% | 0.00% |
| Phishing recall | 85.71% | 0.00% |
| Phishing F1 | 92.31% | 0.00% |
| TN / FP / FN / TP | 35 / 0 / 1 / 6 | 7 / 0 / 7 / 0 |

The 14 controls (TC05–TC18) are handcrafted scenario descriptions, not independently collected real-world phishing messages. Results are preliminary. Aggregate rerun evidence is in `evidence/baseline/`.

## Limitations

- Only 46 source messages, with one positive source in the held-out set.
- All positive training examples have links and originate from APG.
- Seven security-positive controlled cases failed; one Saudi dialect held-out variant failed.
- Obfuscation robustness and independent real-world generalization are not established.

## Future Work

Broader authorized data, word/character features, Arabic-aware preprocessing and robustness evaluation.


The project focuses on multilingual smishing detection.
