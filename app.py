import matplotlib
matplotlib.use("Agg")  # headless backend - required on Streamlit Community Cloud, avoids GUI backend errors

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

from model.logistic_regression import train_model as train_logistic
from model.decision_tree import train_model as train_tree
from model.knn import train_model as train_knn
from model.naive_bayes import train_model as train_nb
from model.random_forest import train_model as train_rf
from model.svm import train_model as train_svm

st.set_page_config(page_title="ML Assignment 2", page_icon="🔢", layout="wide")

FEATURES = [f"pixel_{i:02d}" for i in range(64)]
MODEL_TRAINERS = {
    "Logistic Regression": train_logistic,
    "Decision Tree": train_tree,
    "kNN": train_knn,
    "Naive Bayes": train_nb,
    "Random Forest": train_rf,
    "SVM (RBF)": train_svm,
}


@st.cache_data(show_spinner=False)
def get_training_data():
    """Loads and splits the training data once per app instance (cached)."""
    digits = load_digits()
    X = pd.DataFrame(digits.data, columns=FEATURES)
    y = pd.Series(digits.target, name="target")
    return train_test_split(X, y, test_size=.20, random_state=42, stratify=y)


@st.cache_resource(show_spinner=False)
def get_model(name: str):
    """
    Trains and caches ONE model at a time, keyed by its name.
    This is the key fix for slow/failed Streamlit Cloud deployment:
    the previous version trained all 6 models (including an SVM that runs an
    internal 5-fold probability calibration) before the app could render
    anything. On a free-tier instance (1 shared CPU, ~1 GB RAM) that made the
    first load slow, and if it ran out of memory/time the deployment could
    fail outright. Training lazily, only for the model the user actually
    selects, keeps the first paint fast; each model is cached after its
    first run, so later selections are instant.
    """
    X_train, X_test, y_train, y_test = get_training_data()
    return MODEL_TRAINERS[name](X_train, y_train)


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)
    return pred, {
        "Accuracy": accuracy_score(y, pred),
        "AUC": roc_auc_score(y, proba, multi_class="ovr", average="weighted"),
        "Precision": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y, pred, average="weighted", zero_division=0),
        "F1": f1_score(y, pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
    }


st.title("Machine Learning Classification Dashboard")
st.caption("M.Tech (AIML/DSE) — Machine Learning Assignment 2")

uploaded = st.file_uploader("Upload test data (CSV)", type=["csv"])
if uploaded is None:
    st.info("Upload the supplied test_data.csv file to evaluate the models.")
    st.stop()

df = pd.read_csv(uploaded)
missing = [c for c in FEATURES + ["target"] if c not in df.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

X = df[FEATURES]
y = df["target"].astype(int)

choice = st.selectbox("Select a classification model", list(MODEL_TRAINERS.keys()))

with st.spinner(f"Training {choice} (cached after first run)..."):
    model = get_model(choice)
pred, m = evaluate(model, X, y)

cols = st.columns(6)
for col, (label, value) in zip(cols, m.items()):
    col.metric(label, f"{value:.4f}")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y, pred)
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(cm)
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title(f"{choice} — Confusion Matrix")
ax.set_xticks(range(10))
ax.set_yticks(range(10))
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center")
fig.colorbar(im, ax=ax)
st.pyplot(fig, clear_figure=True)

st.subheader("Classification Report")
st.dataframe(
    pd.DataFrame(classification_report(y, pred, digits=4, output_dict=True)).T.round(4),
    use_container_width=True,
)

st.subheader("All Model Results")
st.caption("First load trains each model once; results are cached for the rest of the session.")
progress = st.progress(0.0, text="Training models...")
rows = []
for i, name in enumerate(MODEL_TRAINERS, start=1):
    mdl = get_model(name)
    _, vals = evaluate(mdl, X, y)
    rows.append({"ML Model Name": name, **vals})
    progress.progress(i / len(MODEL_TRAINERS), text=f"Trained {name}")
progress.empty()
st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True)

st.caption("Models are implemented as Python source files under model/. The uploaded CSV is test data only.")
