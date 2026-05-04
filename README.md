# Student Performance Predictor

A machine learning project to predict whether a student will pass or fail based on their study habits, attendance, and past scores.

---

## Why I built this

I wanted to explore how everyday factors like study hours and attendance actually affect student results. Instead of just reading about ML models, I decided to build one from scratch and see how well it works on real-world-style data.

---

## What it does

- Takes student details as input (study hours, attendance, assignments, etc.)
- Predicts **Pass or Fail** using two ML models
- Shows confidence score and pass probability
- Gives improvement tips if the student is at risk of failing

---

## Models Used

- **Logistic Regression** — good baseline, gives probability output
- **Decision Tree** — easier to interpret, shows which features matter most

Both are compared using accuracy, confusion matrix, ROC-AUC score, and 5-fold cross validation.

---

## Features

| Feature | Description |
|---|---|
| `study_hours_per_day` | How many hours the student studies daily |
| `attendance_percent` | Attendance in percentage |
| `previous_score` | Score in previous exam |
| `assignments_completed` | Number of assignments done out of 10 |
| `sleep_hours` | Daily sleep hours |
| `part_time_job` | Has part-time job or not (0/1) |
| `extracurricular` | Involved in activities or not (0/1) |
| `parent_education` | Parent education level (0 to 3) |

---

## Project Structure

```
student-performance-predictor/
│
├── data/
│   └── students.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   └── scaler.pkl
├── charts/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── study_attendance_analysis.png
├── notebooks/
│   └── student_performance_analysis.ipynb
├── generate_dataset.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## How to run

```bash
# Install dependencies
pip install -r requirements.txt

# Generate the dataset
python generate_dataset.py

# Train the models
python train.py

# Run the predictor
python predict.py
```

When you run `predict.py`, it asks for student details one by one and gives a Pass/Fail prediction with confidence.

---

## Results

Both models performed well on the test set. Decision Tree was slightly more confident on clear cases, while Logistic Regression handled borderline students better. The most important features turned out to be **previous score**, **study hours**, and **attendance** — which makes sense intuitively.

---

## Things I learned

- How to handle feature scaling properly before training
- Why cross validation gives a better picture than just test accuracy
- How to save and reload trained models using joblib
- How class imbalance can affect model results

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12-teal)

---

## Author

**Ajith Kumar**
[LinkedIn](https://www.linkedin.com/in/ajith-python-dev)
