# Robust Arabic-English Smishing Detection

## Overview
A machine learning project for detecting SMS phishing (smishing) in Arabic, English, Saudi dialect, and mixed-language messages.

## Baseline Model
- TF-IDF Vectorizer
- Balanced Logistic Regression
- Word N-grams: (1, 2)
- Maximum Features: 10,000
- Random State: 42

## Dataset
- Total SMS: 322
- Original Messages: 46
- Legitimate: 245
- Phishing: 77
- Language Patterns: 7

## Results

| Metric | Result |
|---|---:|
| Training Accuracy | 100% |
| Validation Accuracy | 96.43% |
| Testing Accuracy | 97.62% |
| Precision | 100% |
| Recall | 85.71% |
| F1-score | 92.31% |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/baseline.py
```

## Future Work
- Dataset expansion
- Hybrid TF-IDF
- Arabic text preprocessing
- Obfuscation testing
- Streamlit application

## Project
CS299 - MEng Cybersecurity Capstone, 2026
