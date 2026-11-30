# Heart Disease Risk Classification

An end-to-end machine learning screening study and editorial web interface that classifies patients into **Heart Disease** or **No Heart Disease** using four routine intake measurements from the UCI Cleveland Heart Disease dataset (`n = 303`).

---

## Overview

Rather than relying on a single classifier or an opaque dashboard, this project compares **five supervised algorithms** side by side through a leakage-free scikit-learn pipeline and presents their predictions in the style of a clinician's paper notes:

- **Dataset**: UCI Cleveland Heart Disease (`id=45`, `303` patients), loaded via `ucimlrepo` with automatic offline fallback to `data/heart.csv`.
- **Target binarization**: Angiographic grade `num = 0` -> `No Heart Disease` (`164`, `54.1%`); `num = 1–4` -> `Heart Disease` (`139`, `45.9%`).
- **Four predictors**:
  - `age` — Age in years (`29–77` in cohort)
  - `chol` — Serum cholesterol in mg/dL (`126–564` in cohort)
  - `trestbps` — Resting systolic blood pressure in mm Hg (`94–200` in cohort)
  - `cp` — Chest pain presentation (`1` Typical angina, `2` Atypical angina, `3` Non-anginal pain, `4` No symptoms / asymptomatic)
- **Algorithms compared**: Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, and SVM (`kernel="rbf"`, `probability=True`).

---

## Project Structure

```text
heart disease project/
├── data/
│   └── heart.csv                     # Local fallback copy of UCI Cleveland dataset
├── notebooks/
│   └── eda_and_modeling.ipynb        # Narrative EDA, CV tuning, slice analysis, & conclusions
├── src/
│   ├── __init__.py
│   ├── config.py                     # Seeds, paths, feature definitions, & editorial palette
│   ├── data.py                       # ucimlrepo/CSV loading, cleaning audit, & EDA plots
│   ├── preprocess.py                 # Stratified 80/20 split & ColumnTransformer pipeline
│   ├── train.py                      # 5-fold stratified GridSearchCV across 5 algorithms
│   └── evaluate.py                   # Test evaluation, recall-first selection, plots, & joblib export
├── web/
│   ├── assets/
│   │   └── heart-note.svg            # Minimal hand-drawn heart & pulse line illustration
│   ├── index.html                    # Editorial single-page intake & model ledger
│   ├── style.css                     # Warm off-white paper styling (Fraunces + DM Sans)
│   └── script.js                     # Slider/number sync, friendly validation, & API bindings
├── models/                           # Saved .joblib pipelines + model_metadata.json
├── outputs/
│   ├── figures/                      # Styled EDA, ROC, confusion matrix, & metric figures
│   └── model_comparison.csv          # Sorted model comparison ledger
├── api.py                            # FastAPI server exposing /, /predict, /models, /health
├── predict.py                        # Reusable predict_patient(age, chol, trestbps, cp) + CLI
├── main.py                           # End-to-end training & evaluation entrypoint
├── requirements.txt
└── README.md
```

---

## Setup

Create and activate a local Python virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

---

## How to Run

### 1. Train & Evaluate All Five Models

```powershell
.\.venv\Scripts\python.exe main.py
```

This runs data loading (`ucimlrepo` id=45 with `data/heart.csv` fallback), cleaning, EDA figure generation, the stratified 80/20 split (`random_state=42`), 5-fold stratified `GridSearchCV`, test-set evaluation, and exports all artifacts to `models/` and `outputs/`.

### 2. Command-Line Patient Inference

```powershell
.\.venv\Scripts\python.exe predict.py --age 54 --chol 240 --trestbps 130 --cp 3
```

Pass `--json` for structured machine-readable output.

### 3. Start the Web Application

```powershell
.\.venv\Scripts\uvicorn.exe api:app --reload
```

Open `http://127.0.0.1:8000` in your browser. API endpoints:
- `GET /` — Editorial web interface
- `POST /predict` — JSON prediction across all 5 saved models + agreement count
- `GET /models` — Model comparison metrics, best-model rationale, and figure paths
- `GET /health` — Readiness check

---

## Model Comparison Results

Sorted by medical-screening priority (Recall, then F1, then ROC-AUC) on the stratified 61-patient test set (`random_state=42`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-Fold CV (F1 ± std) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Nearest Neighbors** *(Selected)* | **0.8197** | **0.7931** | **0.8214** | **0.8070** | **0.8782** | `0.720 ± 0.020` | 3.23 |
| Decision Tree | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8712 | `0.727 ± 0.033` | 20.67 |
| Random Forest | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8680 | `0.726 ± 0.035` | 51.71 |
| Logistic Regression | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8626 | `0.715 ± 0.028` | 1.78 |
| SVM (RBF) | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8528 | `0.732 ± 0.036` | 6.87 |

### Why K-Nearest Neighbors Was Selected
For early cardiac screening, **false negatives** (failing to flag a patient who actually has coronary disease) carry higher clinical cost than **false positives** (flagging a clear patient for follow-up testing). K-Nearest Neighbors (`n_neighbors=21`, Manhattan distance `p=1`, `weights="uniform"`) achieves the highest test recall (**82.1%**, catching `23` of `28` positive test patients with `5` false negatives vs. `6` for the other models), the highest 5-fold CV recall (**76.6%**), the highest F1 (**0.807**), and the highest ROC-AUC (**0.878**).

---

## Key Findings

1. **Chest pain presentation dominates the 4-feature signal**: In this Cleveland angiography cohort, asymptomatic patients (`cp = 4`, `n = 144`) had a **72.9%** heart disease rate, whereas atypical angina (`cp = 2`, `18.0%`) and non-anginal pain (`cp = 3`, `20.9%`) had much lower observed disease prevalence (`r = 0.41` overall for `cp` vs. `0.22` for `age`, `0.15` for `trestbps`, and `0.09` for `chol`).
2. **Numeric vitals overlap heavily across classes**: Mean age (`56.6` vs. `52.6` yrs), resting blood pressure (`134.6` vs. `129.2` mm Hg), and cholesterol (`251.5` vs. `242.6` mg/dL) trend higher in positive cases, yet their distributions overlap broadly—explaining why single thresholds fail.
3. **Why performance is modest (~70–78% typical 4-feature accuracy/F1)**: Across 5-fold stratified CV on the 242 training patients, mean F1 scores lie tightly between **0.715 and 0.732** (and individual holdout splits fluctuate slightly around **75–82%** depending on sample size `n = 61`). Restricting to four routine intake variables excludes the nine stronger ischemic markers from the full UCI study (exercise ECG, ST depression, thallium scan, and vessel fluoroscopy).

---

## Visual Outputs & Screenshots

Generated figures in `outputs/figures/` share the warm-paper editorial palette (`#F6F1E9`, `#1F1D1A`, `#255957`, `#A94438`):

### Web Application Preview
![Web Interface Preview](outputs/figures/ui_preview.png)

### Model Evaluation
![ROC Curves](outputs/figures/roc_curves.png)
![Confusion Matrices](outputs/figures/confusion_matrices.png)
![Metric Comparison](outputs/figures/metric_comparison.png)

### Cohort Exploration (EDA)
![Chest Pain vs. Heart Disease](outputs/figures/eda_cp_vs_target.png)
![Feature Distributions by Class](outputs/figures/eda_distributions_by_class.png)
![Class Balance](outputs/figures/eda_class_balance.png)
![Correlation Heatmap](outputs/figures/eda_correlation_heatmap.png)

---

## Limitations

- **Only four features**: Nine additional diagnostic tests from the original Cleveland dataset (`thalach`, `oldpeak`, `exang`, `ca`, `thal`, etc.) are intentionally excluded to match basic intake inputs, which caps achievable predictive precision and recall.
- **Small historical dataset (`n = 303`)**: Records come from a single U.S. hospital angiography cohort from the late 1980s, where asymptomatic referral bias (`cp = 4`) is much stronger than in general primary-care populations.
- **Educational tool, not a diagnostic instrument**: Nothing produced by these models should be used for medical diagnosis, triage, or treatment decisions. Always consult a licensed clinician.
