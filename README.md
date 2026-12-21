# Banknote Authentication Classification

Binary classification project on `Banknote_Authentication.csv` using **Logistic Regression** and **Gaussian Naive Bayes**.

## Team Contract & Reproducibility Rules

* **Target Column:** `class` (features: `variance`, `skewness`, `curtosis`, `entropy` — keep column order fixed).
* **Dataset Snapshot:** `1,372` rows, `5` columns, `0` missing values (`class` counts: `0` = `762`, `1` = `610`).
* **Train/Test Split:** `test_size=0.2`, `stratify=y`, `random_state=42`.
* **Preprocessing:** Use `Pipeline` with `StandardScaler` fitted strictly on `X_train` to prevent data leakage.
* **Handoff Rule:** Share code/notebook contracts rather than separate split CSV files; run all cells from top to bottom before final submission.

## Final Report Structure (5 Sections)

1. Introduction
2. Dataset description + observations
3. Model building steps
4. Evaluation results and performance metrics
5. Conclusion and notes
