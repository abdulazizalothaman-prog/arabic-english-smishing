# Robust Arabic-English Smishing Detection

A machine learning project for detecting SMS phishing across Arabic, English, Saudi dialect and code-mixed messages.

## Baseline

Word-level TF-IDF (unigrams and bigrams, up to 10,000 features) with class-balanced Logistic Regression (L2, C=1, lbfgs, 1,000 iterations, seed 42). The decision threshold is 0.50. Source-level stratification keeps variants of each message in a single partition.

## Dataset

The APG-only research sample contains 140 messages derived from 20 source messages (63 legitimate and 77 phishing variants) across seven language conditions. The authorized dataset must be obtained separately; it is not included in this repository. See [dataset documentation](docs/dataset_documentation.md) and [licensing notes](docs/dataset_licenses.md).

## Installation and usage

Python 3.13.5 is the recorded experiment version. From the project root (Windows PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the authorized CSV at `data/private/apg_seven_patterns_140rows_features.csv`, then run:

```powershell
.\.venv\Scripts\python.exe src\baseline.py
.\.venv\Scripts\python.exe tests\run_controls.py
```

Generated models and full predictions stay local. See [reproduction instructions](docs/reproducible_setup.md).

## Evaluation results

| Metric | Held-out test | Multilingual controls |
|---|---:|---:|
| Messages | 42 | 14 |
| Accuracy | 97.62% | 71.43% |
| Phishing precision | 95.45% | 66.67% |
| Phishing recall | 100.00% | 85.71% |
| Phishing F1 | 97.67% | 75.00% |
| False-positive rate | 4.76% | 42.86% |
| False-negative rate | 0.00% | 14.29% |
| TN / FP / FN / TP | 20 / 1 / 0 / 21 | 4 / 3 / 1 / 6 |

The 14 controls are handcrafted scenario descriptions, not independently collected SMS. See [evaluation evidence](evidence/baseline/README.md).

## Limitations

- Only 20 source messages; the held-out set contains six source messages (three per class).
- Every positive has a URL and every negative lacks a URL. The structured feature columns are not model inputs, but link tokens may still bias the text classifier.
- The controlled tests exhibit three false positives and one false negative.
- Real-world generalization and obfuscation robustness remain unverified.

## Future work

Collect diverse permission-cleared messages, audit labels, evaluate Arabic-aware normalization, hybrid word/character features and robustness to text perturbations using independent grouped test sets.
