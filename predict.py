"""
predict.py
===========
Interactive CLI tool — enter a student's details and get a prediction.
Run AFTER train.py has been executed.
"""

import joblib
import numpy as np
import os

FEATURES = [
    "study_hours_per_day", "attendance_percent", "previous_score",
    "assignments_completed", "sleep_hours", "part_time_job",
    "extracurricular", "parent_education"
]

MODEL_DIR = "models"


def load_models():
    required = ["logistic_regression.pkl", "decision_tree.pkl", "scaler.pkl"]
    for f in required:
        if not os.path.exists(f"{MODEL_DIR}/{f}"):
            print(f"[!] Model not found: {MODEL_DIR}/{f}")
            print("    Please run  python train.py  first.")
            exit(1)
    lr     = joblib.load(f"{MODEL_DIR}/logistic_regression.pkl")
    dt     = joblib.load(f"{MODEL_DIR}/decision_tree.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    return lr, dt, scaler


def get_input(prompt, min_val, max_val, is_int=False):
    while True:
        try:
            val = float(input(prompt))
            if not (min_val <= val <= max_val):
                print(f"    Please enter a value between {min_val} and {max_val}.")
                continue
            return int(val) if is_int else round(val, 1)
        except ValueError:
            print("    Invalid input. Please enter a number.")


def collect_student_data():
    print("\n" + "="*50)
    print("  STUDENT PERFORMANCE PREDICTOR")
    print("="*50)
    print("  Enter the student's details below:\n")

    data = {
        "study_hours_per_day"  : get_input("  Study hours per day     (1–10) : ", 1, 10),
        "attendance_percent"   : get_input("  Attendance percent       (0–100): ", 0, 100),
        "previous_score"       : get_input("  Previous exam score      (0–100): ", 0, 100),
        "assignments_completed": get_input("  Assignments completed    (0–10) : ", 0, 10, is_int=True),
        "sleep_hours"          : get_input("  Sleep hours per day      (4–10) : ", 4, 10),
        "part_time_job"        : get_input("  Part-time job?           (0=No, 1=Yes): ", 0, 1, is_int=True),
        "extracurricular"      : get_input("  Extracurricular?         (0=No, 1=Yes): ", 0, 1, is_int=True),
        "parent_education"     : get_input("  Parent education level   (0=None, 1=HS, 2=UG, 3=PG): ", 0, 3, is_int=True),
    }
    return data


def predict(data, lr, dt, scaler):
    X = np.array([[data[f] for f in FEATURES]])
    X_sc = scaler.transform(X)

    lr_pred  = lr.predict(X_sc)[0]
    lr_prob  = lr.predict_proba(X_sc)[0]
    dt_pred  = dt.predict(X)[0]
    dt_prob  = dt.predict_proba(X)[0]

    print("\n" + "="*50)
    print("  PREDICTION RESULTS")
    print("="*50)

    for name, pred, prob in [
        ("Logistic Regression", lr_pred, lr_prob),
        ("Decision Tree",       dt_pred, dt_prob),
    ]:
        label      = "PASS ✓" if pred == 1 else "FAIL ✗"
        confidence = prob[pred] * 100
        bar_len    = int(confidence / 5)
        bar        = "█" * bar_len + "░" * (20 - bar_len)

        print(f"\n  [{name}]")
        print(f"  Prediction : {label}")
        print(f"  Confidence : {confidence:.1f}%  |{bar}|")
        print(f"  Pass prob  : {prob[1]*100:.1f}%   Fail prob: {prob[0]*100:.1f}%")

    # Agreement check
    if lr_pred == dt_pred:
        print(f"\n  Both models agree: {'PASS' if lr_pred==1 else 'FAIL'}")
    else:
        print("\n  Models disagree — borderline student!")

    # Advice
    print("\n" + "-"*50)
    print("  Improvement tips:")
    if data["study_hours_per_day"] < 4:
        print("  • Increase daily study time to at least 4 hours")
    if data["attendance_percent"] < 75:
        print("  • Improve attendance — aim for 75%+")
    if data["assignments_completed"] < 7:
        print("  • Complete more assignments regularly")
    if data["sleep_hours"] < 6:
        print("  • Get at least 6–7 hours of sleep")
    print("="*50)


def main():
    lr, dt, scaler = load_models()

    while True:
        data = collect_student_data()
        predict(data, lr, dt, scaler)

        again = input("\n  Predict another student? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Goodbye!\n")
            break


if __name__ == "__main__":
    main()
