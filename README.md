# Robust Arabic-English Smishing Detection

Capstone project starter: independently evaluate SMS phishing detection across Arabic, English, eight code-mixing patterns and text obfuscation. This repository contains a CPU-based TF-IDF + Logistic Regression baseline, synthetic smoke fixtures and a separate multilingual acceptance suite. A multilingual transformer and robust preprocessing are future work, not implemented here.

## Structure

```text
arabic-english-smishing/
├── .gitignore
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── src/
│   └── baseline.py
├── data/
│   ├── smoke/smoke.csv
│   └── private/             # real data, ignored by Git
├── tests/
│   ├── test_cases.csv
│   └── run_acceptance.py
├── docs/
│   └── reproducible_setup.md
├── evidence/smoke/          # synthetic-only execution evidence
├── results/                 # generated outputs, ignored by Git
└── models/                  # optional model storage, ignored by Git
```

## Reproducible setup

See [the reproducible setup section](docs/reproducible_setup.md) for exact versions, Windows/Linux commands, expected outputs, and fair benchmark requirements. Quick run from repository root with an activated Python 3.13 virtual environment:

```bash
python -m pip install -r requirements-lock.txt
python src/baseline.py --data data/smoke/smoke.csv --out results/smoke --seed 42
python tests/run_acceptance.py --model results/smoke/model.joblib --out results/acceptance.csv
```

## Test cases

`tests/test_cases.csv` contains ten independent synthetic fixtures spanning legitimate and fraudulent Arabic, English, and code-mixed messages, including OTP, URLs, promotion, and obfuscation. The ground truth is assigned by the controlled scenario. `.invalid` is a reserved domain; no live phishing links or personal identifiers are included. These are not authentic SMS and are not a statistical benchmark. Do not train on them or on the acceptance outputs. The runner reports mismatches and exits nonzero if any occur.

`data/smoke/smoke.csv` contains 40 artificial fixtures (20 per label). Its phishing fixtures explicitly identify themselves as simulations, so smoke metrics only show that the pipeline runs. Never mix these into research training or testing. The synthetic-only verification evidence is in `evidence/smoke/`.

## Research evaluation

Compare TF-IDF + Logistic Regression and candidate XLM-RoBERTa with basic and robust preprocessing on identical research partitions. Report phishing precision, recall, F1, accuracy, false positive rate, per-pattern performance, clean-to-obfuscated degradation and inference timing under matched conditions. Evaluate a genuinely independent source if available. Existing smishing tools should be assessed for reproducibility; no claim of outperforming them is made here.

Planned code-mixing patterns: EN_AR, AR_EN, EN_AR_EN, AR_EN_AR, AR_CLAUSE_EN, EN_CLAUSE_AR, AR_WITH_EN_TERM, EN_WITH_AR_TERM. Define mutually exclusive annotation rules before reporting per-pattern results. Preserve source IDs, related variants and provenance. Verify licensing and ground truth before importing any real data. Do not map all spam to phishing.

## Git and privacy

This package includes a local Git repository with its initial commit. No GitHub remote was created. To publish privately, create an empty **private** repository on GitHub, then from this directory run:

```bash
git status
git remote add origin https://github.com/YOUR-USERNAME/arabic-english-smishing.git
git push -u origin main
```

Replace `YOUR-USERNAME`. Inspect tracked files before pushing; keep real SMS, credentials, predictions and model artifacts out of Git. No license for the project's own code has been selected. Verify third-party dataset licenses independently. Only load trusted joblib files.
