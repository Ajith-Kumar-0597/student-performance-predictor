"""
train.py
=========
Trains Logistic Regression and Decision Tree models on student data.
Saves trained models to models/ and charts to charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)

os.makedirs("models",  exist_ok=True)
os.makedirs("charts",  exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv("data/students.csv")
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Pass rate     : {df['passed'].mean()*100:.1f}%\n")

FEATURES = [
    "study_hours_per_day", "attendance_percent", "previous_score",
    "assignments_completed", "sleep_hours", "part_time_job",
    "extracurricular", "parent_education"
]
X = df[FEATURES]
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Train models ─────────────────────────────────────────────────────────────
lr  = LogisticRegression(max_iter=1000, random_state=42)
dt  = DecisionTreeClassifier(max_depth=5, random_state=42)

lr.fit(X_train_sc, y_train)
dt.fit(X_train,    y_train)

joblib.dump(lr,     "models/logistic_regression.pkl")
joblib.dump(dt,     "models/decision_tree.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("[✓] Models saved to models/")

# ── Evaluate ─────────────────────────────────────────────────────────────────
for name, model, X_t in [
    ("Logistic Regression", lr, X_test_sc),
    ("Decision Tree",       dt, X_test),
]:
    preds = model.predict(X_t)
    acc   = accuracy_score(y_test, preds)
    cv    = cross_val_score(model,
                            X_train_sc if name == "Logistic Regression" else X_train,
                            y_train, cv=5).mean()
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Test Accuracy : {acc*100:.2f}%")
    print(f"  CV Accuracy   : {cv*100:.2f}%")
    print(classification_report(y_test, preds, target_names=["Fail","Pass"]))

# ── Chart 1 – Confusion Matrix ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, model, X_t) in zip(axes, [
    ("Logistic Regression", lr, X_test_sc),
    ("Decision Tree",       dt, X_test),
]):
    cm = confusion_matrix(y_test, model.predict(X_t))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Fail","Pass"], yticklabels=["Fail","Pass"])
    ax.set_title(f"{name}\nConfusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=150)
plt.close()
print("\n[✓] Saved: charts/confusion_matrix.png")

# ── Chart 2 – ROC Curve ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for name, model, X_t in [
    ("Logistic Regression", lr, X_test_sc),
    ("Decision Tree",       dt, X_test),
]:
    proba     = model.predict_proba(X_t)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc   = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.2f})")

ax.plot([0,1],[0,1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
ax.legend()
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig("charts/roc_curve.png", dpi=150)
plt.close()
print("[✓] Saved: charts/roc_curve.png")

# ── Chart 3 – Feature Importance ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression coefficients
coef = pd.Series(np.abs(lr.coef_[0]), index=FEATURES).sort_values()
coef.plot(kind="barh", ax=axes[0], color="#378ADD")
axes[0].set_title("Logistic Regression\nFeature Importance (|coefficient|)", fontweight="bold")
axes[0].spines[["top","right"]].set_visible(False)

# Decision Tree importance
imp = pd.Series(dt.feature_importances_, index=FEATURES).sort_values()
imp.plot(kind="barh", ax=axes[1], color="#1D9E75")
axes[1].set_title("Decision Tree\nFeature Importance", fontweight="bold")
axes[1].spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=150)
plt.close()
print("[✓] Saved: charts/feature_importance.png")

# ── Chart 4 – Study Hours vs Pass Rate ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

df["study_bin"] = pd.cut(df["study_hours_per_day"], bins=5)
pass_rate = df.groupby("study_bin", observed=True)["passed"].mean() * 100
pass_rate.plot(kind="bar", ax=axes[0], color="#EF9F27", edgecolor="white")
axes[0].set_title("Study Hours vs Pass Rate", fontweight="bold")
axes[0].set_xlabel("Study Hours Per Day")
axes[0].set_ylabel("Pass Rate (%)")
axes[0].tick_params(axis="x", rotation=30)
axes[0].spines[["top","right"]].set_visible(False)

df["att_bin"] = pd.cut(df["attendance_percent"], bins=5)
att_rate = df.groupby("att_bin", observed=True)["passed"].mean() * 100
att_rate.plot(kind="bar", ax=axes[1], color="#D85A30", edgecolor="white")
axes[1].set_title("Attendance % vs Pass Rate", fontweight="bold")
axes[1].set_xlabel("Attendance Percent")
axes[1].set_ylabel("Pass Rate (%)")
axes[1].tick_params(axis="x", rotation=30)
axes[1].spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("charts/study_attendance_analysis.png", dpi=150)
plt.close()
print("[✓] Saved: charts/study_attendance_analysis.png")

print("\n✅ Training complete! Run predict.py to make predictions.")
