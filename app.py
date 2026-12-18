"""
Adult Census Income - Machine Learning project (Streamlit GUI)

Run with:   streamlit run app.py

The sidebar follows the mandatory workflow:
 1. Load the uncleaned dataset          5. Apply Machine Learning model(s)
 2. Initial data visualization          6. Evaluate and discuss the results
 3. Preprocessing and cleaning          7. Predict (try the trained model)
 4. Visualization after preprocessing
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import ml_utils as mu

st.set_page_config(page_title="Adult Census Income - ML Project", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

DEFAULT_CSV = Path(__file__).parent / "adult.csv"
STEPS = [
    "1. Load the dataset",
    "2. Initial visualization",
    "3. Preprocessing & cleaning",
    "4. Visualization after cleaning",
    "5. Apply a ML model",
    "6. Evaluate & discuss",
    "7. Predict (try it)",
]
ss = st.session_state


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def goto(step: str):
    """Callback used by the 'next step' buttons."""
    ss["step"] = step


def next_button(current: int):
    if current < len(STEPS) - 1:
        st.divider()
        st.button(f"Next: {STEPS[current + 1]}  →", on_click=goto, args=(STEPS[current + 1],),
                  key=f"next_{current}")


def require(key: str, message: str):
    if key not in ss:
        st.warning(message)
        st.stop()


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def grid_axes(n: int, ncols: int = 3, w: float = 4.2, h: float = 3.2):
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes[:n]


def reset_from(level: str):
    """Forget results that depend on something the user just changed."""
    order = ["raw", "clean", "results"]
    for key in order[order.index(level):]:
        ss.pop(key, None)
    if level == "raw":
        for k in ("report", "bounds", "cfg"):
            ss.pop(k, None)
    if level == "clean":
        for k in ("report", "bounds", "cfg"):
            ss.pop(k, None)


# ----------------------------------------------------------------------------
# Plot functions (re-used before and after cleaning)
# ----------------------------------------------------------------------------
def plot_missing(df: pd.DataFrame):
    miss = mu.missing_summary(df)
    miss = miss[miss > 0].sort_values()
    if miss.empty:
        st.success("No missing values in this dataset.")
        return
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(miss) + 1.5))
    ax.barh(miss.index, miss.values, color="#d9534f")
    for i, v in enumerate(miss.values):
        ax.text(v, i, f" {v} ({v / len(df):.1%})", va="center")
    ax.set_xlabel("Missing cells (NaN or '?')")
    ax.set_title("Missing values per column")
    ax.set_xlim(0, miss.max() * 1.25)
    show(fig)


def plot_target(df: pd.DataFrame):
    counts = df[mu.TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(5, 3.4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, hue=counts.index.astype(str), legend=False)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_title(f"Target distribution ({mu.TARGET})")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.2)
    show(fig)


def plot_hist(df: pd.DataFrame):
    cols = mu.numeric_columns(df)
    fig, axes = grid_axes(len(cols))
    for ax, c in zip(axes, cols):
        sns.histplot(df[c], bins=30, ax=ax, color="#4c72b0")
        ax.set_title(c)
        ax.set_xlabel("")
    show(fig)


def plot_box(df: pd.DataFrame):
    cols = mu.numeric_columns(df)
    fig, axes = grid_axes(len(cols))
    for ax, c in zip(axes, cols):
        sns.boxplot(y=df[c], ax=ax, color="#8fb8de", flierprops={"markersize": 2})
        ax.set_title(c)
        ax.set_ylabel("")
    show(fig)


def plot_cat(df: pd.DataFrame, col: str, by_target: bool):
    order = df[col].value_counts().index.tolist()
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(order) + 1.8))
    if by_target:
        sns.countplot(data=df, y=col, order=order, hue=mu.TARGET, ax=ax)
    else:
        sns.countplot(data=df, y=col, order=order, ax=ax, color="#4c72b0")
    ax.set_title(f"{col}" + (f" by {mu.TARGET}" if by_target else ""))
    show(fig)


def plot_corr(df: pd.DataFrame):
    num = mu.numeric_columns(df)
    if len(num) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation matrix (numeric columns)")
    show(fig)


def categorical_picker(df: pd.DataFrame, key: str):
    cats = [c for c in mu.text_columns(df) if c != mu.TARGET]
    c1, c2 = st.columns([2, 1])
    col = c1.selectbox("Categorical column", cats, key=f"cat_{key}")
    by_t = c2.checkbox(f"Split by {mu.TARGET}", value=True, key=f"bt_{key}")
    plot_cat(df, col, by_t)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 Adult Census Income")
    st.caption("Machine Learning project · Programming for Data Science")
    step = st.radio("Workflow", STEPS, key="step")
    cur = STEPS.index(step)
    st.markdown("**Progress**")
    st.markdown(
        f"{'✅' if 'raw' in ss else '⬜'} Dataset loaded  \n"
        f"{'✅' if 'clean' in ss else '⬜'} Data cleaned  \n"
        f"{'✅' if 'results' in ss else '⬜'} Model trained"
    )
    if st.button("Reset project", key="btn_reset"):
        for k in ["raw", "clean", "results", "report", "bounds", "cfg"]:
            ss.pop(k, None)
        st.rerun()

st.title(step)

# ----------------------------------------------------------------------------
# Step 1 - load the uncleaned dataset
# ----------------------------------------------------------------------------
if cur == 0:
    st.caption("Load the raw dataset exactly as it is. Nothing is cleaned in this step.")
    source = st.radio("Data source", ["Use adult.csv from the project folder", "Upload a CSV file"],
                      horizontal=True, key="w_source")
    uploaded = None
    if source.startswith("Upload"):
        uploaded = st.file_uploader("Choose a CSV file", type="csv", key="w_upload")

    if st.button("Load dataset", type="primary", key="btn_load"):
        try:
            if uploaded is not None:
                data = pd.read_csv(uploaded)
            elif source.startswith("Use"):
                data = pd.read_csv(DEFAULT_CSV)
            else:
                data = None
                st.warning("Please choose a file first.")
        except FileNotFoundError:
            data = None
            st.error(f"adult.csv was not found next to app.py ({DEFAULT_CSV}). Upload it instead.")
        if data is not None:
            if mu.TARGET not in data.columns:
                st.error(f"The dataset must contain a '{mu.TARGET}' column.")
            else:
                reset_from("raw")
                ss["raw"] = data
                st.success("Dataset loaded.")

    if "raw" in ss:
        raw = ss["raw"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(raw):,}")
        c2.metric("Columns", raw.shape[1])
        c3.metric("Memory", f"{raw.memory_usage(deep=True).sum() / 1e6:.1f} MB")
        st.subheader("First rows")
        st.dataframe(raw.head(20))
        left, right = st.columns(2)
        with left:
            st.subheader("Column types")
            st.dataframe(pd.DataFrame({"dtype": raw.dtypes.astype(str), "unique values": raw.nunique()}))
        with right:
            st.subheader("Numeric summary")
            st.dataframe(raw.describe().T.round(2))
        next_button(cur)
    else:
        st.info("Click **Load dataset** to start.")

# ----------------------------------------------------------------------------
# Step 2 - initial visualization (raw data)
# ----------------------------------------------------------------------------
elif cur == 1:
    require("raw", "Load the dataset first (Step 1).")
    raw = ss["raw"]
    st.caption("Explore the raw data to discover its problems before touching it.")

    miss = mu.missing_summary(raw)
    dups = int(raw.duplicated().sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Missing cells (NaN or '?')", f"{int(miss.sum()):,}")
    c3.metric("Duplicate rows", dups)
    c4.metric("Columns with missing values", int((miss > 0).sum()))

    st.subheader("Missing values")
    plot_missing(raw)

    st.subheader("Target distribution")
    left, right = st.columns([1, 1])
    with left:
        plot_target(raw)

    st.subheader("Numeric columns: distributions")
    plot_hist(raw)

    st.subheader("Numeric columns: box plots and outliers")
    plot_box(raw)
    st.caption("Outlier counts with the two methods from the lecture (IQR 1.5 rule and |z| > 3):")
    st.dataframe(mu.outlier_summary(raw))

    st.subheader("Categorical columns")
    categorical_picker(raw, "raw")

    st.subheader("Correlation")
    left, _ = st.columns([1, 1])
    with left:
        plot_corr(raw)

    st.subheader("Problems found in the raw data")
    problems = []
    for c, n in miss[miss > 0].items():
        problems.append(f"**{c}**: {n:,} missing values ({n / len(raw):.1%}).")
    if dups:
        problems.append(f"**{dups}** exact duplicate rows.")
    ws = sum(int((raw[c].notna() & (raw[c] != raw[c].str.strip())).sum()) for c in mu.text_columns(raw))
    if ws:
        problems.append(f"{ws} text cells with extra leading/trailing spaces.")
    out = mu.outlier_summary(raw)
    for c, r in out.iterrows():
        if r["Z outliers"] > 0:
            problems.append(f"**{c}**: {int(r['Z outliers'])} outliers by Z-score, {int(r['IQR outliers'])} by IQR.")
    for c in mu.CAPITAL_COLS:
        if c in raw:
            problems.append(f"**{c}** is highly skewed: {(raw[c] == 0).mean():.1%} of the values are 0.")
    share = raw[mu.TARGET].value_counts(normalize=True)
    problems.append(f"The target is imbalanced: {share.index[0]} = {share.iloc[0]:.1%}, "
                    f"{share.index[1]} = {share.iloc[1]:.1%}.")
    high = [c for c in mu.text_columns(raw) if c != mu.TARGET and raw[c].nunique() > 10]
    if high:
        problems.append("High-cardinality categorical columns: " + ", ".join(f"{c} ({raw[c].nunique()})" for c in high) + ".")
    if {"education", "education.num"} <= set(raw.columns):
        problems.append("**education** and **education.num** carry the same information (redundant).")
    if "fnlwgt" in raw.columns:
        problems.append("**fnlwgt** is a census sampling weight, not a personal attribute, so it is not useful for prediction.")
    for p in problems:
        st.markdown(f"- {p}")
    next_button(cur)

# ----------------------------------------------------------------------------
# Step 3 - preprocessing and cleaning
# ----------------------------------------------------------------------------
elif cur == 2:
    require("raw", "Load the dataset first (Step 1).")
    raw = ss["raw"]
    st.caption("Choose the cleaning techniques, then press **Apply cleaning**. "
               "Scaling and encoding are applied later, inside the model pipeline (Step 5), "
               "so they are fitted on the training data only (no data leakage).")

    left, right = st.columns(2)
    with left:
        st.subheader("Inconsistent / invalid values")
        strip_text = st.checkbox("Remove leading/trailing spaces in text", value=True, key="w_strip")
        tokens = st.checkbox("Treat '?' (and empty / NA strings) as missing values", value=True, key="w_tokens")
        drop_dups = st.checkbox("Drop duplicate rows", value=True, key="w_dups")

        st.subheader("Missing values")
        strat = st.radio(
            "Strategy",
            ["mode", "unknown", "drop"],
            format_func={"mode": "Fill with the mode (median for numbers)",
                         "unknown": "Fill with a new category 'Unknown'",
                         "drop": "Drop rows with missing values"}.get,
            key="w_missing",
        )
        st.caption("Mode / median are computed on the whole dataset in this step (simple approach).")

        st.subheader("Columns")
        drop_cols = st.multiselect(
            "Drop columns", [c for c in raw.columns if c != mu.TARGET],
            default=[c for c in ["fnlwgt"] if c in raw.columns], key="w_drop",
            help="fnlwgt is a census sampling weight; it does not describe the person.")

    with right:
        st.subheader("Outliers")
        method = st.selectbox("Method", list(mu.OUTLIER_METHODS), format_func=mu.OUTLIER_METHODS.get,
                              index=3, key="w_outlier")
        num_cols = mu.numeric_columns(raw)
        out_cols = st.multiselect(
            "Apply to columns", num_cols,
            default=[c for c in ["age", "hours.per.week"] if c in num_cols],
            disabled=(method == "none"), key="w_outcols")
        c1, c2 = st.columns(2)
        k = c1.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.5, key="w_k")
        z = c2.slider("Z-score threshold", 2.0, 4.0, 3.0, 0.5, key="w_z")
        st.caption("Outliers found with the current settings:")
        st.dataframe(mu.outlier_summary(raw, k, z)[["IQR outliers", "Z outliers"]])
        st.info("Tip: IQR flags every non-zero capital.gain/loss (the IQR is 0) and 28% of hours.per.week, "
                "so be careful. An outlier is not always an error.")

        st.subheader("Skewed columns")
        log_cap = st.checkbox("Apply log(1 + x) to capital.gain and capital.loss", value=True, key="w_log")

    if st.button("Apply cleaning", type="primary", key="btn_clean"):
        cfg = mu.CleaningConfig(
            strip_text=strip_text, tokens_to_nan=tokens, drop_duplicates=drop_dups,
            missing_strategy=strat, drop_columns=drop_cols, outlier_method=method,
            outlier_columns=out_cols, iqr_k=k, z_threshold=z, log_capital=log_cap)
        reset_from("clean")
        clean, report, bounds = mu.clean_dataset(raw, cfg)
        ss.update(clean=clean, report=report, bounds=bounds, cfg=cfg)

    if "clean" in ss:
        rep, clean = ss["report"], ss["clean"]
        st.success("Cleaning applied.")
        st.subheader("What changed")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{rep['rows_after']:,}", f"{rep['rows_after'] - rep['rows_before']:,}")
        c2.metric("Columns", rep["cols_after"], rep["cols_after"] - rep["cols_before"])
        c3.metric("Missing cells", rep["missing_after"], rep["missing_after"] - rep["missing_before"])
        c4.metric("Duplicate rows", rep["duplicates_after"], rep["duplicates_after"] - rep["duplicates_before"])
        lines = [
            f"Text cells fixed (extra spaces): **{rep['whitespace_fixed']}**",
            f"Missing-value markers ('?' etc.) converted to NaN: **{rep['tokens_replaced']}**",
            f"Duplicate rows removed: **{rep['duplicates_removed']}**",
            f"Columns dropped: **{', '.join(rep['columns_dropped']) or 'none'}**",
            f"Missing cells handled: **{rep['missing_cells_handled']}** "
            f"(rows dropped because of them: {rep['rows_dropped_missing']})",
        ]
        if rep["outlier_method"] != "none":
            counts = ", ".join(f"{c}: {n}" for c, n in rep["outlier_counts"].items()) or "none"
            lines.append(f"Outliers found with *{mu.OUTLIER_METHODS[rep['outlier_method']]}* → {counts}"
                         + (f" (rows removed: {rep['rows_dropped_outliers']})" if "rows_dropped_outliers" in rep else ""))
        if rep["log_transformed"]:
            lines.append("log(1 + x) applied to: **" + ", ".join(rep["log_transformed"]) + "**")
        for line in lines:
            st.markdown(f"- {line}")
        if rep["identical_rows_after_drop"]:
            st.caption(f"Note: after dropping the ID-like column, {rep['identical_rows_after_drop']} rows look identical. "
                       "They are different people, not duplicates, so they are kept.")
        st.subheader("Cleaned data (first rows)")
        st.dataframe(clean.head(20))
        next_button(cur)

# ----------------------------------------------------------------------------
# Step 4 - visualization after cleaning
# ----------------------------------------------------------------------------
elif cur == 3:
    require("clean", "Clean the data first (Step 3).")
    raw, clean, rep = ss["raw"], ss["clean"], ss["report"]
    st.caption("Same plots as Step 2, now on the cleaned dataset, plus a before / after comparison.")

    st.subheader("Data quality: before vs after")
    st.dataframe(pd.DataFrame({
        "Before": [rep["rows_before"], rep["cols_before"], rep["missing_before"], rep["duplicates_before"]],
        "After": [rep["rows_after"], rep["cols_after"], rep["missing_after"], rep["duplicates_after"]],
    }, index=["Rows", "Columns", "Missing cells", "Duplicate rows"]))

    st.subheader("Missing values")
    plot_missing(clean)

    st.subheader("Target distribution")
    left, _ = st.columns(2)
    with left:
        plot_target(clean)

    st.subheader("Numeric columns: distributions")
    plot_hist(clean)

    st.subheader("Numeric columns: box plots")
    plot_box(clean)
    st.dataframe(mu.outlier_summary(clean))

    st.subheader("Before vs after for one column")
    common = [c for c in clean.columns if c in raw.columns and c != mu.TARGET]
    col = st.selectbox("Column", common, key="cmp_col")
    if pd.api.types.is_numeric_dtype(clean[col]):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6))
        for j, (name, d) in enumerate([("Before", raw), ("After", clean)]):
            sns.histplot(d[col], bins=30, ax=axes[0, j], color="#4c72b0")
            axes[0, j].set_title(f"{name}: {col}")
            sns.boxplot(x=d[col], ax=axes[1, j], color="#8fb8de")
        show(fig)
        stats = pd.DataFrame({"Before": raw[col].describe(), "After": clean[col].describe()}).round(2)
        st.dataframe(stats.T)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.35 * raw[col].nunique() + 2.2))
        for ax, (name, d) in zip(axes, [("Before", raw), ("After", clean)]):
            order = d[col].value_counts().index
            sns.countplot(data=d, y=col, order=order, ax=ax, color="#4c72b0")
            ax.set_title(f"{name}: {col}")
        show(fig)

    st.subheader("Categorical columns")
    categorical_picker(clean, "clean")

    st.subheader("Correlation")
    left, _ = st.columns(2)
    with left:
        plot_corr(clean)
    next_button(cur)

# ----------------------------------------------------------------------------
# Step 5 - apply machine learning model(s)
# ----------------------------------------------------------------------------
elif cur == 4:
    require("clean", "Clean the data first (Step 3).")
    clean = ss["clean"]
    st.caption("Pipeline: split → (scale + encode, fitted on train only) → model.")
    left, right = st.columns(2)
    with left:
        models = st.multiselect("Models", mu.MODEL_NAMES, default=["Logistic Regression", "Random Forest"], key="w_models")
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05, key="w_test")
        seed = st.number_input("Random state", 0, 9999, 42, key="w_seed")
        balanced = st.checkbox("Class weight = balanced (helps the minority class)", value=False, key="w_balanced")
    with right:
        scaler = st.selectbox("Scaling", mu.SCALERS, key="w_scaler")
        hc = st.radio("native.country encoding (many categories)",
                      ["binary", "onehot"],
                      format_func={"binary": "Binary encoding (fewer columns)", "onehot": "One-Hot encoding"}.get,
                      key="w_hc")
        n_trees = st.slider("Random Forest: number of trees", 50, 400, 200, 50, key="w_trees")
        k_nn = st.slider("KNN: number of neighbours (k)", 3, 31, 15, 2, key="w_knn")
    st.markdown(
        "- **education** → OrdinalEncoder (explicit order) &nbsp;•&nbsp; other categorical columns → One-Hot  \n"
        "- **income** (target) → LabelEncoder &nbsp;•&nbsp; `education.num` is not used because it duplicates `education`."
    )

    if st.button("Train", type="primary", key="btn_train", disabled=not models):
        bar = st.progress(0.0, text="Starting ...")
        ss["results"] = mu.train_models(
            clean, models, test_size=test_size, random_state=int(seed), scaler_name=scaler,
            high_card_encoding=hc, balanced=balanced, n_estimators=n_trees, k=k_nn,
            progress_cb=lambda p, t: bar.progress(min(p, 1.0), text=t))
        bar.empty()
    if "results" in ss:
        res = ss["results"]
        st.success(f"Trained {', '.join(res['models'])}.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Training rows", f"{res['n_train']:,}")
        c2.metric("Test rows", f"{res['n_test']:,}")
        c3.metric("Features after encoding", res["n_features_after_encoding"])
        st.dataframe(pd.DataFrame({n: m["metrics"] for n, m in res["models"].items()}).T.round(3))
        next_button(cur)

# ----------------------------------------------------------------------------
# Step 6 - evaluate and discuss
# ----------------------------------------------------------------------------
elif cur == 5:
    require("results", "Train at least one model first (Step 5).")
    res = ss["results"]
    names = list(res["models"])
    pos = res["positive"]
    st.caption(f"Positive class = **{pos}**. Metrics are computed on the held-out test set "
               f"({res['n_test']:,} rows).")

    table = pd.DataFrame({n: m["metrics"] for n, m in res["models"].items()}).T
    st.subheader("Metrics")
    st.dataframe(table.round(3))
    st.caption(f"Majority-class baseline accuracy: {res['baseline_accuracy']:.3f}")

    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    long = table[metric_cols].reset_index(names="Model").melt("Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.barplot(data=long, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(names), frameon=False)
    show(fig)

    st.subheader("Confusion matrices")
    cols = st.columns(len(names))
    for col, n in zip(cols, names):
        with col:
            fig, ax = plt.subplots(figsize=(4, 3.4))
            sns.heatmap(res["models"][n]["confusion"], annot=True, fmt="d", cmap="Blues", cbar=False,
                        xticklabels=res["classes"], yticklabels=res["classes"], ax=ax)
            ax.set_yticklabels(res["classes"], rotation=0)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(n)
            show(fig)

    st.subheader("ROC curves")
    left, _ = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for n in names:
            fpr, tpr = res["models"][n]["roc"]
            ax.plot(fpr, tpr, label=f"{n} (AUC = {table.loc[n, 'ROC-AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right")
        show(fig)

    with_imp = [n for n in names if res["models"][n]["importance"] is not None]
    if with_imp:
        st.subheader("Most influential features")
        pick = st.selectbox("Model", with_imp, key="imp_model")
        imp = res["models"][pick]["importance"].sort_values(ascending=False).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(imp.index, imp.values, color="#4c72b0")
        ax.set_title(f"{pick}: top 15 features")
        ax.set_xlabel("|coefficient|" if pick == "Logistic Regression" else "Importance")
        show(fig)

    st.subheader("Discussion")
    for line in mu.discuss(res):
        st.markdown(f"- {line}")
    next_button(cur)

# ----------------------------------------------------------------------------
# Step 7 - predict with the trained model
# ----------------------------------------------------------------------------
else:
    require("results", "Train at least one model first (Step 5).")
    res, raw, clean, cfg, bounds = ss["results"], ss["raw"], ss["clean"], ss["cfg"], ss["bounds"]
    st.caption("Describe a person; the trained pipeline applies the same cleaning and encoding and predicts the income class.")
    feats = res["feature_columns"]
    model_name = st.selectbox("Model", list(res["models"]), key="pred_model")

    edu_levels = mu.education_order(clean) if "education" in clean else []
    edu_num = {}
    if {"education", "education.num"} <= set(raw.columns):
        edu_num = dict(zip(raw["education"].str.strip(), raw["education.num"]))
    user_numeric = [c for c in ["age", "capital.gain", "capital.loss", "hours.per.week"] if c in feats]

    with st.form("predict_form"):
        values, cols = {}, st.columns(3)
        for i, c in enumerate(feats):
            box = cols[i % 3]
            if c in user_numeric:
                lo, hi = int(raw[c].min()), int(raw[c].max())
                default = 0 if c in mu.CAPITAL_COLS else int(raw[c].median())
                values[c] = box.number_input(c, lo, hi, default, key=f"p_{c}")
            elif c == "education":
                values[c] = box.selectbox(c, edu_levels, index=min(8, len(edu_levels) - 1), key=f"p_{c}")
            elif not pd.api.types.is_numeric_dtype(clean[c]):
                options = sorted(clean[c].dropna().unique().tolist())
                values[c] = box.selectbox(c, options, key=f"p_{c}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = {}
        for c in feats:
            if c in values:
                v = values[c]
                if c in bounds:                                   # same capping as in Step 3
                    v = min(max(v, bounds[c][0]), bounds[c][1])
                if cfg.log_capital and c in mu.CAPITAL_COLS:      # same log transform as in Step 3
                    v = float(np.log1p(max(v, 0)))
                row[c] = v
            elif c == "education.num":
                row[c] = edu_num.get(values.get("education"), clean[c].median())
            else:
                row[c] = clean[c].median()
        row_df = pd.DataFrame([row])[feats]
        pipe = res["models"][model_name]["pipeline"]
        proba = float(pipe.predict_proba(row_df)[0, 1])
        label = res["classes"][int(proba >= 0.5)]
        c1, c2 = st.columns(2)
        c1.metric("Predicted income class", label)
        c2.metric(f"Probability of {res['positive']}", f"{proba:.1%}")
        st.progress(proba)
        with st.expander("Values sent to the model (after cleaning)"):
            st.dataframe(row_df)
