"""Streamlit application for Spambase Email Classification using KNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.stats import entropy, ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "spambase.data"
NAMES_PATH = PROJECT_DIR / "spambase.names"
SUMMARY_CSV = PROJECT_DIR / "outputs" / "model_comparison_summary.csv"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

st.set_page_config(
    page_title="Spambase KNN Classifier | Email Analytics",
    page_icon="📧",
    layout="wide",
)

BG_URL = "https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1920&q=80"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(rgba(5, 10, 22, 0.60), rgba(5, 10, 22, 0.70)),
                    url("{BG_URL}") no-repeat center center fixed;
        background-size: cover;
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] {{
        background-color: rgba(0, 0, 0, 0.80) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.15);
    }}
    .glass-card {{
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        color: #FFFFFF;
    }}
    [data-testid="stMetric"] {{
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 1rem;
    }}
    h1, h2, h3, h4, h5, h6, p, label, span, div, .stMarkdown {{
        color: #FFFFFF !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

TOP_10_FEATURES = [
    "char_freq_!",
    "char_freq_$",
    "word_freq_remove",
    "word_freq_free",
    "word_freq_money",
    "word_freq_your",
    "word_freq_hp",
    "word_freq_george",
    "capital_run_length_average",
    "capital_run_length_longest",
]

FEATURE_INSIGHTS = {
    "char_freq_!": "Exclamation mark frequency strongly spikes in promotional and phishing spam.",
    "char_freq_$": "Dollar sign frequency is a classic monetary-lure indicator for spam emails.",
    "word_freq_remove": "Unsubscribe/removal phrasing frequently appears in bulk commercial spam.",
    "word_freq_free": "Promotional 'free' offers correlate positively with spam classification.",
    "word_freq_money": "Financial-promise vocabulary elevates spam probability.",
    "word_freq_your": "Direct-marketing second-person phrasing is elevated in spam.",
    "word_freq_hp": "Hewlett-Packard corporate email marker strongly indicates legitimate Ham.",
    "word_freq_george": "Personal/workplace name marker strongly indicates legitimate Ham.",
    "capital_run_length_average": "Sustained ALL-CAPS sequences are much higher in aggressive spam.",
    "capital_run_length_longest": "Long unbroken uppercase runs signal urgent/spammy formatting.",
}


def apply_transparent_plotly(fig: go.Figure) -> go.Figure:
    """Apply transparent dark styling to Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FFFFFF"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", font=dict(color="#FFFFFF")),
        xaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.12)", zerolinecolor="rgba(255,255,255,0.2)"),
    )
    return fig


@st.cache_data
def load_spambase_data() -> pd.DataFrame | None:
    """Load Spambase dataset and parse feature names."""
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
    """Load saved benchmark CSV if available."""
    return pd.read_csv(SUMMARY_CSV) if SUMMARY_CSV.exists() else None


@st.cache_resource
def build_models(
    df: pd.DataFrame, k: int, weights: str, p_val: int, feature_subset: list[str]
) -> tuple[Pipeline, RandomForestClassifier, dict[str, float]]:
    """Train cached KNN classifier and RF explainer on selected features."""
    X = df[feature_subset]
    y = df["is_spam"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    knn_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, p=p_val)),
        ]
    )
    knn_pipe.fit(X_train, y_train)
    y_pred = knn_pipe.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }
    rf = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    return knn_pipe, rf, metrics


def compute_separability(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rank features using KS statistic and KL Divergence between Spam and Ham."""
    spam_df = df[df["is_spam"] == 1]
    ham_df = df[df["is_spam"] == 0]
    rows = []
    for feat in features:
        s_vals = spam_df[feat].dropna().values
        h_vals = ham_df[feat].dropna().values
        if len(s_vals) < 10 or len(h_vals) < 10:
            continue
        ks_stat, ks_p = ks_2samp(s_vals, h_vals)
        bins = np.histogram_bin_edges(np.concatenate([s_vals, h_vals]), bins=25)
        p_hist, _ = np.histogram(s_vals, bins=bins)
        q_hist, _ = np.histogram(h_vals, bins=bins)
        p_prob = (p_hist + 1e-6) / (p_hist.sum() + 1e-6 * len(p_hist))
        q_prob = (q_hist + 1e-6) / (q_hist.sum() + 1e-6 * len(q_hist))
        rows.append(
            {
                "Feature": feat,
                "KS Statistic": round(float(ks_stat), 4),
                "KS p-value": f"{ks_p:.2e}",
                "KL Divergence": round(float(entropy(p_prob, q_prob)), 4),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["Feature", "KS Statistic", "KS p-value", "KL Divergence"])
    return pd.DataFrame(rows).sort_values("KS Statistic", ascending=False).reset_index(drop=True)


df = load_spambase_data()
summary_df = load_summary()

# --- Sidebar Navigation & Filters ---
st.sidebar.title("📧 Spambase Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📧 Overview", "📊 Feature Analytics", "🛡️ Spam Classifier"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Dataset & Model Filters")
class_filter = st.sidebar.multiselect(
    "Email Class",
    options=[0, 1],
    default=[0, 1],
    format_func=lambda x: "Ham (Legitimate)" if x == 0 else "Spam",
)
k_val = st.sidebar.slider("KNN Neighbors (k)", min_value=1, max_value=31, value=9, step=2)
weights_opt = st.sidebar.selectbox("Distance Weighting", ["distance", "uniform"])
metric_opt = st.sidebar.selectbox("Distance Metric", ["Euclidean (p=2)", "Manhattan (p=1)"])
p_val = 2 if "2" in metric_opt else 1

if df is not None:
    cap_max = float(min(df["capital_run_length_average"].max(), 100.0))
    cap_range = st.sidebar.slider("Avg Capital Run Length", 1.0, cap_max, (1.0, cap_max))
    filtered_df = df[
        df["is_spam"].isin(class_filter)
        & (df["capital_run_length_average"] >= cap_range[0])
        & (df["capital_run_length_average"] <= cap_range[1])
    ].copy()
    knn_pipe, rf_explainer, live_metrics = build_models(df, k_val, weights_opt, p_val, TOP_10_FEATURES)
else:
    filtered_df = None
    knn_pipe, rf_explainer, live_metrics = None, None, {}

# --- Page 1: Overview ---
if page == "📧 Overview":
    st.title("📧 Spambase Email Classification (KNN)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Emails", f"{len(df):,}" if df is not None else "4,601")
    k2.metric("Spam Ratio", f"{df['is_spam'].mean():.1%}" if df is not None else "39.4%")
    k3.metric("Top-20 Accuracy", "92.51%")
    k4.metric("Model Type", f"KNN (k={k_val})")

    st.markdown(
        """
        <div class="glass-card">
        <h3>🎯 Overcoming the Curse of Dimensionality</h3>
        <p>Distance-based learners like <b>K-Nearest Neighbors (KNN)</b> degrade in high-dimensional spaces when noisy
        or redundant word frequencies dilute Euclidean/Manhattan distances.</p>
        <ul>
            <li><b>Standardization:</b> <code>StandardScaler</code> normalizes disparate scales (word percentages vs. capital run lengths).</li>
            <li><b>Feature Selection:</b> Reducing <b>57 → 20 features</b> via Random Forest Gini & Mutual Information improved
            Accuracy from <code>91.75%</code> to <code>92.51%</code> and cut inference latency by <code>33.7%</code>.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if summary_df is not None:
        st.subheader("Saved Benchmark Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

# --- Page 2: Feature Analytics ---
elif page == "📊 Feature Analytics":
    st.title("📊 Feature Separability & Dimensionality Reduction")
    if filtered_df is None or len(filtered_df) < 20:
        st.warning("Not enough rows match the current sidebar filters or dataset is missing.")
    else:
        st.markdown('<div class="glass-card"><h3>1. Feature Separability Ranking (KS Test & KL Divergence)</h3></div>', unsafe_allow_html=True)
        sep_df = compute_separability(filtered_df, TOP_10_FEATURES)
        if sep_df.empty:
            st.info("Select both **Ham** and **Spam** in the sidebar filter to compute KS & KL separability.")
        else:
            st.dataframe(sep_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="glass-card"><h3>2. Feature Distribution & SHAP-Style Impact</h3></div>', unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        selected_feat = c1.selectbox("Select Feature", TOP_10_FEATURES)
        plot_mode = c2.radio("Plot Type", ["Violin Plot", "KDE Plot"], horizontal=True)

        plot_df = filtered_df[[selected_feat, "is_spam"]].copy()
        plot_df["Class"] = plot_df["is_spam"].map({0: "Ham (Safe)", 1: "Spam"})
        # Clip extreme 99th percentile tail for cleaner visual inspection
        q99 = plot_df[selected_feat].quantile(0.98)
        plot_df = plot_df[plot_df[selected_feat] <= max(q99, 1e-3)]

        if plot_mode == "Violin Plot":
            fig = px.violin(
                plot_df,
                x="Class",
                y=selected_feat,
                color="Class",
                box=True,
                points=False,
                color_discrete_map={"Ham (Safe)": "#39FF14", "Spam": "#DC143C"},
                title=f"{selected_feat} Distribution (Clipped at 98th Percentile)",
            )
            st.plotly_chart(apply_transparent_plotly(fig), use_container_width=True)
        else:
            ham_vals = plot_df[plot_df["is_spam"] == 0][selected_feat].values
            spam_vals = plot_df[plot_df["is_spam"] == 1][selected_feat].values
            if len(ham_vals) > 5 and len(spam_vals) > 5 and np.std(ham_vals) > 0 and np.std(spam_vals) > 0:
                fig = ff.create_distplot(
                    [ham_vals, spam_vals],
                    ["Ham (Safe)", "Spam"],
                    colors=["#39FF14", "#DC143C"],
                    show_hist=False,
                    show_rug=False,
                )
                fig.update_layout(title=f"KDE Density: {selected_feat}")
                st.plotly_chart(apply_transparent_plotly(fig), use_container_width=True)
            else:
                st.info("Insufficient variance or both classes required for KDE plot.")

        importances = dict(zip(TOP_10_FEATURES, rf_explainer.feature_importances_))
        spam_mean = filtered_df[filtered_df["is_spam"] == 1][selected_feat].mean()
        ham_mean = filtered_df[filtered_df["is_spam"] == 0][selected_feat].mean()
        direction = "higher" if spam_mean > ham_mean else "lower"
        st.markdown(
            f"""
            <div class="glass-card">
            <b>SHAP-Style Model Insight ({selected_feat}):</b><br>
            • Random Forest Importance: <code>{importances.get(selected_feat, 0.0):.2%}</code><br>
            • Interpretation: {FEATURE_INSIGHTS[selected_feat]}<br>
            • Directional Impact: Spam emails show <b>{direction}</b> average values
              (<code>{spam_mean:.3f}</code> vs. Ham <code>{ham_mean:.3f}</code>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="glass-card"><h3>3. PCA 2D Projection & Approximate Decision Boundary</h3></div>', unsafe_allow_html=True)
        if filtered_df["is_spam"].nunique() == 2:
            X_pca_in = StandardScaler().fit_transform(filtered_df[TOP_10_FEATURES])
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X_pca_in)
            lr = LogisticRegression().fit(coords, filtered_df["is_spam"].values)

            x_min, x_max = coords[:, 0].min() - 0.5, min(coords[:, 0].max() + 0.5, 10.0)
            xs = np.linspace(x_min, x_max, 100)
            w0, w1 = lr.coef_[0]
            ys = -(w0 * xs + lr.intercept_[0]) / (w1 + 1e-8)

            pca_df = pd.DataFrame(
                {
                    "PC1": coords[:, 0],
                    "PC2": coords[:, 1],
                    "Class": filtered_df["is_spam"].map({0: "Ham (Safe)", 1: "Spam"}),
                }
            )
            fig_pca = px.scatter(
                pca_df.sample(min(1500, len(pca_df)), random_state=42),
                x="PC1",
                y="PC2",
                color="Class",
                opacity=0.7,
                color_discrete_map={"Ham (Safe)": "#39FF14", "Spam": "#DC143C"},
                title=f"2-Component PCA (Explained Variance: {pca.explained_variance_ratio_.sum():.1%})",
            )
            fig_pca.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name="Approx. Decision Boundary",
                    line=dict(color="#00E5FF", width=2.5, dash="dash"),
                )
            )
            st.plotly_chart(apply_transparent_plotly(fig_pca), use_container_width=True)

# --- Page 3: Spam Classifier ---
else:
    st.title("🛡️ Live KNN Spam Classifier")
    if knn_pipe is None:
        st.warning("Spambase data files were not found.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Live Accuracy", f"{live_metrics['accuracy']:.2%}")
        m2.metric("Precision", f"{live_metrics['precision']:.2%}")
        m3.metric("Recall", f"{live_metrics['recall']:.2%}")
        m4.metric("F1-Score", f"{live_metrics['f1']:.2%}")

        medians = df[TOP_10_FEATURES].median().to_dict()
        with st.form("spam_classifier_form"):
            col_l, col_r = st.columns(2)
            inputs: dict[str, float] = {}
            for idx, feat in enumerate(TOP_10_FEATURES):
                target = col_l if idx < 5 else col_r
                inputs[feat] = target.number_input(
                    feat, min_value=0.0, value=round(float(medians[feat]), 3), format="%.3f"
                )
            submitted = st.form_submit_button("Analyze Email")

        if submitted:
            X_in = pd.DataFrame([inputs])[TOP_10_FEATURES]
            proba = knn_pipe.predict_proba(X_in)[0]
            spam_prob = float(proba[1])
            is_spam = spam_prob >= 0.5
            label_text = "SPAM DETECTED" if is_spam else "LEGITIMATE EMAIL (HAM)"
            color_hex = "#DC143C" if is_spam else "#39FF14"

            res_col, gauge_col = st.columns([1, 1.3])
            with res_col:
                st.markdown(
                    f"""
                    <div class="glass-card" style="border-color: {color_hex}; text-align: center; padding: 2rem;">
                        <h2 style="color: {color_hex} !important; margin-bottom: 0.5rem;">{label_text}</h2>
                        <p style="font-size: 1.2rem;">Spam Probability: <b>{spam_prob:.2%}</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with gauge_col:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=spam_prob * 100.0,
                        number={"suffix": "%", "font": {"color": "#FFFFFF"}},
                        title={"text": "Spam Confidence Level", "font": {"color": "#FFFFFF"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#FFFFFF"},
                            "bar": {"color": color_hex},
                            "bgcolor": "rgba(255,255,255,0.1)",
                            "steps": [
                                {"range": [0, 50], "color": "rgba(57, 255, 20, 0.25)"},
                                {"range": [50, 100], "color": "rgba(220, 20, 60, 0.25)"},
                            ],
                        },
                    )
                )
                st.plotly_chart(apply_transparent_plotly(fig_gauge), use_container_width=True)
