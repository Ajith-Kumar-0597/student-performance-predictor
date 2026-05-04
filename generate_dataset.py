"""
generate_dataset.py
====================
Generates a realistic synthetic student dataset and saves it to data/students.csv
Run this ONCE before running train.py or predict.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 1000

study_hours     = np.random.uniform(1, 10, N)
attendance      = np.random.uniform(40, 100, N)
prev_score      = np.random.uniform(30, 100, N)
assignments     = np.random.randint(0, 11, N)
sleep_hours     = np.random.uniform(4, 9, N)
part_time_job   = np.random.choice([0, 1], N, p=[0.7, 0.3])
extracurricular = np.random.choice([0, 1], N, p=[0.5, 0.5])
parent_edu      = np.random.choice([0, 1, 2, 3], N)

score = (
    study_hours     * 3.5 +
    attendance      * 0.3 +
    prev_score      * 0.4 +
    assignments     * 1.5 +
    sleep_hours     * 1.2 -
    part_time_job   * 4.0 +
    extracurricular * 2.0 +
    parent_edu      * 1.5 +
    np.random.normal(0, 5, N)
)

passed = (score >= 55).astype(int)

df = pd.DataFrame({
    "study_hours_per_day" : np.round(study_hours, 1),
    "attendance_percent"  : np.round(attendance, 1),
    "previous_score"      : np.round(prev_score, 1),
    "assignments_completed": assignments,
    "sleep_hours"         : np.round(sleep_hours, 1),
    "part_time_job"       : part_time_job,
    "extracurricular"     : extracurricular,
    "parent_education"    : parent_edu,
    "passed"              : passed,
})

df.to_csv("data/students.csv", index=False)
print(f"[✓] Dataset saved → data/students.csv  ({N} students)")
print(f"    Pass rate: {passed.mean()*100:.1f}%")
print(df.head())
