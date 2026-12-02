"""Streamlit application for Spambase Email Classification using KNN."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "spambase.data"
NAMES_PATH = PROJECT_DIR / "spambase.names"
SUMMARY_CSV = PROJECT_DIR / "outputs" / "model_comparison_summary.csv"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

st.set_page_config(
    page_title="Spambase KNN Classification",
    page_icon="📧",
    layout="wide",
)

st.title("📧 Spambase Email Classification (KNN)")
st.caption(
    "Evaluating the impact of feature selection and hyperparameter tuning on distance-based "
    "spam classification using the UCI Spambase Dataset (4,601 emails, 57 features)."
)


@st.cache_data
def load_spambase_data() -> pd.DataFrame | None:
    """Load the Spambase dataset and parse feature names from spambase.names."""
    data_file = DATA_PATH if DATA_PATH.exists() else PROJECT_DIR / "data" / "spambase.data"
    names_file = NAMES_PATH if NAMES_PATH.exists() else PROJECT_DIR / "data" / "spambase.names"
    if not data_file.exists() or not names_file.exists():
        return None

    feature_names: list[str] = []
    with names_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("|") or line.startswith("1, 0"):
                continue
            if ":" in line:
                feature_names.append(line.split(":")[0].strip())

    return pd.read_csv(data_file, header=None, names=feature_names + ["is_spam"])


@st.cache_data
def load_summary() -> pd.DataFrame | None:
    """Load saved model comparison metrics if available."""
    if SUMMARY_CSV.exists():
        return pd.read_csv(SUMMARY_CSV)
    return None


df = load_spambase_data()
summary_df = load_summary()

tab_results, tab_interactive, tab_eda = st.tabs(
    ["Benchmark Results", "Interactive KNN Explorer", "Dataset Explorer"]
)

with tab_results:
    st.subheader("Saved Model Comparison Summary")
    if summary_df is not None:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    else:
        st.info("`outputs/model_comparison_summary.csv` not found. Run `python run_full_analysis.py` to generate it.")

    png_files = sorted(OUTPUTS_DIR.glob("*.png")) if OUTPUTS_DIR.exists() else []
    if png_files:
        selected_plot = st.selectbox("Inspect Saved Evaluation Plot", png_files, format_func=lambda p: p.name)
        st.image(str(selected_plot), use_container_width=True)

with tab_interactive:
    st.subheader("Live KNN Experimentation")
    if df is None:
        st.warning("Spambase data files (`spambase.data` / `spambase.names`) were not found.")
    else:
        col1, col2, col3 = st.columns(3)
        n_neighbors = col1.slider("Number of Neighbors (k)", min_value=1, max_value=31, value=9, step=2)
        weights = col2.selectbox("Weighting Scheme", ["distance", "uniform"])
        metric_p = col3.selectbox("Distance Metric", ["Euclidean (p=2)", "Manhattan (p=1)"])
        p_val = 2 if "2" in metric_p else 1

        X = df.drop(columns=["is_spam"])
        y = df["is_spam"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, p=p_val)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
        m2.metric("Precision", f"{precision_score(y_test, y_pred):.2%}")
        m3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")
        m4.metric("F1-Score", f"{f1_score(y_test, y_pred):.2%}")

with tab_eda:
    st.subheader("Dataset Overview")
    if df is None:
        st.warning("Spambase data files were not found.")
    else:
        counts = df["is_spam"].value_counts().rename(index={0: "Ham (0)", 1: "Spam (1)"})
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Emails", f"{len(df):,}")
        c2.metric("Features", f"{df.shape[1] - 1}")
        c3.metric("Spam Rate", f"{df['is_spam'].mean():.2%}")

        st.bar_chart(counts)
        st.dataframe(df.head(25), use_container_width=True)
