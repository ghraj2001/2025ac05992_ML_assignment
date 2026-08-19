# Machine Learning Assignment 2 — Classification Model Comparison Dashboard

## a. Problem Statement
The goal of this assignment is to implement and compare multiple supervised classification
algorithms on a single dataset, and to expose the trained models through an interactive
Streamlit web application so that anyone can upload test data, pick a model, and view its
evaluation metrics, confusion matrix, and classification report — without needing to run any
code locally.

## b. Dataset Description
**Dataset:** UCI ML Hand-written Digits dataset (Optical Recognition of Handwritten Digits),
loaded via `sklearn.datasets.load_digits`, which is the same dataset UCI hosts, pre-packaged as
8×8 grayscale pixel-intensity images flattened into 64 numeric features.

| Property | Value |
|---|---|
| Instances | 1,797 |
| Features | 64 (pixel intensities `pixel_00` … `pixel_63`, values 0–16) |
| Target classes | 10 (digits 0–9, multi-class classification) |
| Train/test split | 80% / 20%, stratified, `random_state=42` |

This satisfies the assignment's minimum requirements of **≥ 12 features** and **≥ 500
instances**.

> **Note on originality:** Because `load_digits` is a very commonly used convenience dataset,
> if your instructor's anti-plagiarism check flags "same dataset across students," consider
> swapping in a different Kaggle/UCI dataset with ≥12 features and ≥500 rows (e.g. a churn,
> credit, or medical dataset). The code is modular — only `get_training_data()` in `app.py`
> needs to change to point at your CSV; every model file in `model/` will keep working as-is
> as long as the new dataset's target column is numeric/encoded.

## c. GitHub Repository Link
**GitHub Repository:** `PASTE_YOUR_GITHUB_REPO_LINK_HERE`

The repository contains:
```
project-folder/
│-- app.py
│-- requirements.txt
│-- runtime.txt
│-- README.md
│-- test_data.csv
│-- model/
    │-- __init__.py
    │-- logistic_regression.py
    │-- decision_tree.py
    │-- knn.py
    │-- naive_bayes.py
    │-- random_forest.py
    │-- svm.py
```

## d. Models Used

Six classification models were implemented on the same dataset and split (the assignment
brief lists five named models but states "all the 6 ML models" — an SVM (RBF kernel) is
included as the sixth to satisfy that count):

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors Classifier
4. Gaussian Naive Bayes Classifier
5. Random Forest Classifier (Ensemble)
6. Support Vector Machine (RBF kernel)

Each model lives in its own file under `model/`, exposing a single `train_model(X_train,
y_train)` function, so each is independently readable, testable, and swappable.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9722 | 0.9991 | 0.9724 | 0.9722 | 0.9722 | 0.9692 |
| Decision Tree | 0.8194 | 0.9124 | 0.8216 | 0.8194 | 0.8172 | 0.8001 |
| kNN | 0.9667 | 0.9950 | 0.9675 | 0.9667 | 0.9664 | 0.9631 |
| Naive Bayes | 0.8111 | 0.9707 | 0.8480 | 0.8111 | 0.8151 | 0.7940 |
| Random Forest (Ensemble) | 0.9667 | 0.9992 | 0.9673 | 0.9667 | 0.9664 | 0.9631 |
| SVM (RBF) | 0.9806 | 0.9996 | 0.9810 | 0.9806 | 0.9805 | 0.9784 |

*(Metrics computed on the held-out 20% split; `AUC`, `Precision`, `Recall`, `F1` use
weighted, one-vs-rest averaging for multi-class scoring. Re-run the app to reproduce these
exact numbers, or check `model_metrics.csv` if included in your repo.)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong linear baseline (97.2% accuracy). The pixel features are close to linearly separable once scaled, so a simple linear decision boundary already does most of the work. |
| Decision Tree | Weakest of the six (81.9% accuracy). A single tree overfits the training split and cannot capture the smooth, correlated structure across neighboring pixels as well as ensemble or margin-based methods. |
| kNN | Very strong (96.7% accuracy). Distance-based classification works well here because similar digits produce genuinely similar pixel vectors, and `weights="distance"` helps borderline cases. |
| Naive Bayes | Weaker than the linear/ensemble models (81.1% accuracy) despite a high AUC (0.97). The Gaussian independence assumption is violated since neighboring pixels are correlated, which hurts hard-label accuracy even though the model still ranks classes reasonably well. |
| Random Forest (Ensemble) | Strong and stable (96.7% accuracy, highest AUC among the non-SVM models). Averaging many decision trees fixes the single tree's overfitting problem almost entirely. |
| SVM (RBF) | **Best overall** (98.1% accuracy, 0.9996 AUC). The RBF kernel captures non-linear boundaries between digit classes better than any other model here, at the cost of being the slowest to train. |
| **Overall Winner for this dataset** | **SVM (RBF)** — highest accuracy, AUC, precision, recall, F1, and MCC of all six models. Logistic Regression is the best simple/fast alternative if training speed matters more than the last 1% of accuracy. |

## Streamlit App Features
- ✅ Dataset upload option (CSV) — only **test data** is uploaded; models train on the
  pre-defined data split internally, keeping the upload small and Streamlit Cloud's free tier
  fast.
- ✅ Model-selection dropdown across all 6 implemented models.
- ✅ Live display of Accuracy, AUC, Precision, Recall, F1, and MCC for the selected model.
- ✅ Confusion matrix (heatmap with per-cell counts).
- ✅ Full classification report table (per-class precision/recall/F1/support).
- ✅ All-model comparison table so every model's results on your test data are visible in one
  place.

## Run in BITS Virtual Lab
Open the BITS Virtual Lab terminal, clone/upload this project folder, then run:

```bash
cd ML_Assignment_2
python -m pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` isn't found on PATH, run it as a module instead:

```bash
python -m streamlit run app.py
```

The terminal prints a local URL (typically `http://localhost:8501`). Open it in the lab's
browser/port-forwarded interface, then upload `test_data.csv` in the app.

**Required proof:** take one screenshot showing the app running inside the BITS Virtual Lab
and include it in your submitted PDF, as required by the assignment.

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub with `app.py`, `requirements.txt`, `runtime.txt`, and the
   `model/` folder at the paths shown above.
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) and sign in with GitHub.
3. Click **New app** → select this repository, branch (`main`), and `app.py` as the entry
   point.
4. **Before clicking Deploy**, open **Advanced settings** and explicitly pick **Python 3.11**
   (see "Fixing slow/failed deployments" below — this step matters).
5. Click **Deploy** and wait for the build to finish.

### Fixing slow / failing deployments (what was wrong before)
The most common reason a Streamlit Cloud deployment hangs or fails while the exact same app
runs fine locally is a **Python version mismatch during the build**, not the app's own logic:

- Streamlit Community Cloud's build machine doesn't always honor `runtime.txt` — it can boot
  a much newer Python (3.13/3.14) than expected. If `requirements.txt` pins **old exact
  versions** (e.g. `numpy==2.1.3`, `scikit-learn==1.6.1`), pip may find no pre-built wheel for
  that newer Python and either (a) try to compile the package from source, which is very slow
  and often times out, or (b) fail outright with a "Failed building wheel" error.
- **Fix applied here:** `requirements.txt` now uses minimum-version bounds
  (`numpy>=2.1`, `scikit-learn>=1.6`, etc.) instead of exact pins, so pip always resolves to a
  current release with a pre-built wheel for whatever Python the build machine actually uses.
- **Belt-and-braces fix:** a `runtime.txt` (`python-3.11`) is included, **and** the Python
  version is also selected manually under **Advanced settings** at deploy time, since multiple
  users have reported `runtime.txt` being silently ignored on Community Cloud. Advanced
  settings is the mechanism Streamlit's own docs point to for controlling the Python version.
- **App-level fix:** the app used to train all 6 models (including an SVM with an internal
  5-fold probability calibration) before rendering anything, which made the very first load
  slow on the free tier's single shared CPU. `app.py` now trains models **lazily and one at a
  time** via `st.cache_resource`, keyed by model name — the selected model trains first so the
  page renders quickly, and every model is cached after its first run so later reruns are
  instant.
- Also added `matplotlib.use("Agg")` at the top of `app.py` to force the headless rendering
  backend Streamlit Cloud's server requires, instead of relying on auto-detection.

If a deployment still fails, check **Manage app → logs** on Streamlit Cloud for the exact
package/line that failed to build — that's almost always more informative than the generic
"Oh no" error page.

## requirements.txt
```
streamlit>=1.48
pandas>=2.3
numpy>=2.1
scikit-learn>=1.6
matplotlib>=3.10
```

## Live Streamlit App
**Live Streamlit App:** `PASTE_YOUR_LIVE_STREAMLIT_APP_LINK_HERE`

## Academic Integrity
This code is a starting scaffold. Review, understand, and customize the model
hyperparameters, dataset, and observations before submission, and keep your own Git commit
history — copy-pasted repos and identical outputs across students will be flagged per the
assignment's anti-plagiarism checks.
