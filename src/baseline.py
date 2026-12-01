import pandas as pd
import re
import joblib
import time

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# 1. Load dataset

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "data/private/apg_arabic_seven_patterns_clean.csv"
)

df.columns = df.columns.str.strip().str.lower()

# 2. Clean dataset

df["label"] = df["label"].astype("string").str.strip().str.lower()

df["label"] = df["label"].map({
    "ham": 0,
    "0": 0,
    "0.0": 0,
    "smishing": 1,
    "1": 1,
    "1.0": 1
})

df = df.dropna(subset=["label", "source_id"]).copy()
df["label"] = df["label"].astype(int)

df["text"] = df["text"].fillna("").astype(str).str.strip()
df = df[df["text"] != ""].copy()

# Remove duplicates and conflicting labels

df["key"] = df["text"].apply(
    lambda x: re.sub(r"\s+", " ", x.casefold()).strip()
)

df = df[df.groupby("key")["label"].transform("nunique") == 1]

df = df.drop_duplicates(subset=["key"])

print("Total messages:", len(df))
print("Original messages:", df["source_id"].nunique())

print("\nLabel distribution:")
print(df["label"].value_counts())

# 3. Split dataset by source_id

assert df.groupby("source_id")["label"].nunique().eq(1).all()

groups = df[["source_id", "label"]].drop_duplicates()

# Training: 36 original messages
# Holdout: 10 original messages

train, hold = train_test_split(
    groups,
    test_size=10,
    random_state=42,
    stratify=groups["label"]
)

# Validation: 4 original messages
# Testing: 6 original messages

val, test = train_test_split(
    hold,
    test_size=6,
    random_state=42,
    stratify=hold["label"]
)

train_df = df[df["source_id"].isin(train["source_id"])]
val_df = df[df["source_id"].isin(val["source_id"])]
test_df = df[df["source_id"].isin(test["source_id"])]

X_train, y_train = train_df["text"], train_df["label"]
X_val, y_val = val_df["text"], val_df["label"]
X_test, y_test = test_df["text"], test_df["label"]

# 4. Check data leakage

train_ids = set(train_df["source_id"])
val_ids = set(val_df["source_id"])
test_ids = set(test_df["source_id"])

assert not train_ids.intersection(test_ids)
assert not train_ids.intersection(val_ids)
assert not val_ids.intersection(test_ids)

assert train_ids | val_ids | test_ids == set(df["source_id"])

print("\nSource ID overlap: 0")
print("No source-level data leakage detected")

print("\nTraining messages:", len(X_train))
print("Validation messages:", len(X_val))
print("Testing messages:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

# 5. Build Balanced Logistic Regression model

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        lowercase=True
    )),

    ("logreg", LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=42,
        solver="lbfgs",
        class_weight="balanced"
    ))
])

# 6. Train model and measure training time

start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

# Verify model configuration

print("\n=== MODEL CONFIGURATION ===")

print("Class Weight:",
      model.named_steps["logreg"].class_weight)

print("Max Iterations:",
      model.named_steps["logreg"].max_iter)

print("Random State:",
      model.named_steps["logreg"].random_state)

print("Solver:",
      model.named_steps["logreg"].solver)

# 7. Predict

train_pred = model.predict(X_train)
val_pred = model.predict(X_val)

# Measure testing prediction time

start = time.perf_counter()

test_pred = model.predict(X_test)

prediction_time = time.perf_counter() - start

# 8. Compare accuracy

print("\n=== MODEL ACCURACY ===")

print("Training Accuracy:",
      accuracy_score(y_train, train_pred))

print("Validation Accuracy:",
      accuracy_score(y_val, val_pred))

print("Testing Accuracy:",
      accuracy_score(y_test, test_pred))

# 9. Classification report

print("\n=== CLASSIFICATION REPORT ===")

print(classification_report(
    y_test,
    test_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0
))

# 10. Confusion matrix

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\n=== CONFUSION MATRIX ===")
print(cm)

print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)

fpr = fp / (fp + tn) if fp + tn else float("nan")
fnr = fn / (fn + tp) if fn + tp else float("nan")

print("False Positive Rate:", fpr)
print("False Negative Rate:", fnr)

# 11. Evaluate each language pattern

results = test_df.copy()

results["prediction"] = test_pred

results["phishing_score"] = model.predict_proba(X_test)[:, 1]

results["correct"] = (
    results["label"] == results["prediction"]
)

print("\n=== ACCURACY BY LANGUAGE PATTERN ===")

print(results.groupby("pattern")["correct"].mean() * 100)

# 12. Save results and model

results_dir = BASE_DIR / "results"
models_dir = BASE_DIR / "models"

results_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)

results.to_csv(
    results_dir / "balanced_test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

model_path = models_dir / "balanced_model.joblib"

joblib.dump(model, model_path)

print("\nBalanced model and results saved successfully.")

# 13. Computational performance

model_size = model_path.stat().st_size / 1024

print("\n=== COMPUTATIONAL PERFORMANCE ===")

print(f"Training Time: {training_time:.6f} seconds")

print(f"Prediction Time: {prediction_time:.6f} seconds")

print(f"Average Time per SMS: "
      f"{prediction_time / len(X_test) * 1000:.6f} ms")

print(f"Model Size: {model_size:.2f} KiB")

print("Training Device: CPU")

# 14. Error analysis

errors = results[results["correct"] == False]

print("\n=== ERROR ANALYSIS ===")

print(errors[[
    "pattern",
    "label",
    "prediction",
    "phishing_score"
]])

errors.to_csv(
    results_dir / "misclassified.csv",
    index=False,
    encoding="utf-8-sig"
)