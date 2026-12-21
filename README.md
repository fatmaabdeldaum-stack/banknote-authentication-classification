# Banknote Authentication Classification

Binary classification project on `Banknote_Authentication.csv` using **Logistic Regression** and **Gaussian Naive Bayes**[cite: 1, 2, 12, 15].

---

## 1. Introduction

This project addresses the **Banknote Authentication** binary classification task using wavelet-transformed image features extracted from banknote specimens[cite: 1, 12, 15]. Two baseline supervised classifiers—**Logistic Regression** and **Gaussian Naive Bayes**—are trained and evaluated under a reproducible workflow in Google Colab / Jupyter Notebook[cite: 1, 2, 12, 15].

---

## 2. Dataset Description & Observations

- **Source file:** `Banknote_Authentication.csv`[cite: 12, 15]
- **Shape:** `1,372` rows, `5` columns (`4` features + `1` target)[cite: 12, 15]
- **Missing values:** `0` across all columns[cite: 12, 15]
- **Duplicate rows:** `24` exact duplicates detected during EDA (kept in the current notebook run for reproducibility; document whether deduplication is applied before retraining)[cite: 12]
- **Class balance (`class`):**
  - `0`: `762` samples (`55.54%`)[cite: 12, 15]
  - `1`: `610` samples (`44.46%`)[cite: 12, 15]

| Column | Type | Role | Short Description |
| :--- | :--- | :--- | :--- |
| `variance` | `float64` | Feature | Variance of the wavelet-transformed image[cite: 12, 15] |
| `skewness` | `float64` | Feature | Skewness of the wavelet-transformed image[cite: 12, 15] |
| `curtosis` | `float64` | Feature | Kurtosis of the wavelet-transformed image[cite: 12, 15] |
| `entropy` | `float64` | Feature | Entropy of the image[cite: 12, 15] |
| `class` | `int64` | Target | Binary authentication label (`0` vs. `1`)[cite: 12, 15] |

---

## 3. Model Building Steps & Reproducibility Contract

1. **Load & EDA:** Read `Banknote_Authentication.csv`, inspect `shape`, `head()`, `info()`, `describe()`, `isnull().sum()`, `duplicated().sum()`, and class distribution[cite: 12].
2. **Train/Test Split:** `80/20` split (`test_size=0.2`, `stratify=y`, `random_state=42`) yielding `X_train` (`1097, 4`) and `X_test` (`275, 4`)[cite: 1, 2, 12].
3. **Feature Scaling & Training (Current Notebook Implementation):**
   - Fit `StandardScaler` strictly on `X_train` (`X_train_s = scaler.fit_transform(X_train)`), transform `X_test` (`X_test_s = scaler.transform(X_test)`), and train `LogisticRegression(max_iter=1000)` on `X_train_s`[cite: 12].
   - Train `GaussianNB()` on unscaled `X_train` and evaluate on `X_test`[cite: 12].
   - *Note:* If refactoring to `sklearn.pipeline.Pipeline`, keep each estimator's preprocessing explicit (e.g., `StandardScaler` + `LogisticRegression`, and `GaussianNB` on raw features unless intentionally scaled)[cite: 12, 15].
4. **Handoff Rule:** Share notebook/code updates rather than separate split CSV files, clear stale outputs if needed, and run cells sequentially from top to bottom before final submission[cite: 1, 12, 15].

---

## 4. Evaluation Results & Performance Metrics

Evaluated on the held-out test set (`275` samples: `153` in class `0`, `122` in class `1`)[cite: 12]:

| Model | Accuracy | Precision | Recall | F1 | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **0.971** | **0.938** | **1.000** | **0.968** | `[[145, 8], [0, 122]]` |
| **Gaussian Naive Bayes** | 0.858 | 0.849 | 0.828 | 0.838 | `[[135, 18], [21, 101]]` |

- **Key observations:** Logistic Regression outperforms Gaussian Naive Bayes across all reported metrics (`+0.113` accuracy), achieving `1.000` recall on class `1` (`0` false negatives) with `8` false positives on class `0`[cite: 12].

---

## 5. Conclusion & Notes

- **Logistic Regression** is the stronger model on this dataset under the current split and preprocessing setup[cite: 1, 12].
- Before final submission, confirm team eligibility requirements (4–5 members, same section, single-gender team) and verify that the final `.ipynb` in the repository is valid JSON with sequential execution outputs[cite: 1, 2, 13].
