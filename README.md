# Heart Disease Risk Classification

An educational cardiac risk classification app that compares five scikit-learn models (`Logistic Regression`, `K-Nearest Neighbors`, `Decision Tree`, `Random Forest`, `SVM (RBF)`) trained on the UCI Cleveland Heart Disease dataset (`n = 303`) using four routine intake readings (`age`, `chol`, `trestbps`, `cp`), served via FastAPI and a static editorial frontend.

**Live demo:** `https://your-deployment.vercel.app` *(replace with your Vercel URL after deploying)*

![Heart Disease Risk Classification UI](docs/screenshots/ui-preview.png)

---

## Run Locally

Install the runtime dependencies and start the FastAPI server from the repository root:

```bash
pip install -r requirements.txt
uvicorn api:app
```

Open `http://127.0.0.1:8000` in your browser. Pre-trained pipelines (`models/*.joblib`) and precomputed evaluation metrics (`models/metrics.json`) are committed so the server starts without retraining.

To retrain models, regenerate figures, run notebooks, or run the test suite locally:

```bash
pip install -r requirements-dev.txt
python main.py
pytest -v
```

---

## Model Comparison Results

Evaluated on the stratified 80/20 holdout test set (`n = 61`, `random_state = 42`), sorted by screening priority (Recall, then F1, then ROC-AUC):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-Fold CV (F1 +/- std) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Nearest Neighbors** *(Selected)* | **0.8197** | **0.7931** | **0.8214** | **0.8070** | **0.8782** | `0.720 +/- 0.020` | 8.04 |
| Decision Tree | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8712 | `0.727 +/- 0.033` | 52.47 |
| Random Forest | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8680 | `0.726 +/- 0.035` | 92.00 |
| Logistic Regression | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8626 | `0.715 +/- 0.028` | 4.27 |
| SVM (RBF) | 0.8197 | 0.8148 | 0.7857 | 0.8000 | 0.8528 | `0.732 +/- 0.036` | 7.29 |

**K-Nearest Neighbors** (`n_neighbors=21`, Manhattan distance `p=1`, `weights="uniform"`) is selected as the primary screening model because it delivers the highest test recall (`82.1%`, `5` false negatives vs. `6` for the other models), highest F1 (`0.807`), and highest ROC-AUC (`0.878`).

---

## Limitations

- **Only four features**: Nine stronger diagnostic variables from the full Cleveland dataset (exercise ECG, ST depression, fluoroscopy, thallium stress scans, etc.) are excluded, which keeps 5-fold cross-validated F1 modest (`~0.72–0.73`).
- **Small historical cohort (`303` rows)**: Collected at the Cleveland Clinic angiography lab in the late 1980s, where asymptomatic referral bias (`cp = 4`) is higher than in general primary care.
- **Educational project only**: Not a medical device or diagnostic tool. Never use these outputs to diagnose, rule out, or adjust clinical treatment—always consult a qualified physician.

---

## License & Dataset Citation

- Code is licensed under the [MIT License](LICENSE).
- Dataset: Janosi, Andras, William Steinbrunn, Matthias Pfisterer, and Robert Detrano. *"Heart Disease."* UCI Machine Learning Repository (1988), DOI: [`10.24432/C52P4X`](https://doi.org/10.24432/C52P4X) (CC BY 4.0). See [CITATION](CITATION).
