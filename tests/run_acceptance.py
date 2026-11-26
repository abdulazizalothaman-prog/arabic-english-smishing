"""Run held-out synthetic acceptance cases against a trusted locally trained model."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--cases', default='tests/test_cases.csv')
p.add_argument('--out', default='results/acceptance.csv')
a = p.parse_args()
cases = pd.read_csv(a.cases, keep_default_na=False)
model = joblib.load(a.model)  # Only load trusted locally produced artifacts.
cases['predicted'] = model.predict(cases['text'])
cases['passed'] = cases['expected'] == cases['predicted']
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cases.to_csv(a.out, index=False)
print(cases[['id', 'language', 'expected', 'predicted', 'passed']].to_string(index=False))
print(f"Acceptance: {cases.passed.sum()}/{len(cases)} passed")
raise SystemExit(0 if cases.passed.all() else 1)
