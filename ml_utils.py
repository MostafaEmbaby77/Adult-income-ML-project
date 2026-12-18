"""
ml_utils.py
-----------
Logic for the Adult Census Income project (no Streamlit code here):

    * data-quality helpers (missing values, outlier tables)
    * clean_dataset()      -> Step 3: preprocessing & cleaning
    * BinaryEncoder        -> binary encoding taught in Data Preprocessing 1
    * build_preprocessor() -> scaling + encoding (fitted on TRAIN data only)
    * train_models()       -> Step 5: train / evaluate models
    * discuss()            -> Step 6: automatic discussion of the results
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

TARGET = "income"
CAPITAL_COLS = ["capital.gain", "capital.loss"]
HIGH_CARDINALITY_COLS = ["native.country"]
# Values that mean "missing" in raw files (the Adult dataset uses "?")
MISSING_TOKENS = ["?", "", " ", "NA", "N/A", "n/a", "nan", "NaN", "null", "None"]
# Fallback order if education.num is not available
EDUCATION_ORDER = [
    "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th",
    "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors",
    "Masters", "Prof-school", "Doctorate",
]

OUTLIER_METHODS = {
    "none": "None (keep everything)",
    "iqr_cap": "IQR - cap values at the fences",
    "iqr_remove": "IQR - remove rows",
    "z_cap": "Z-score - cap values at mean ± z·std",
    "z_remove": "Z-score - remove rows",
}
SCALERS = ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"]
MODEL_NAMES = ["Logistic Regression", "Random Forest", "KNN"]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def missing_summary(df: pd.DataFrame) -> pd.Series:
    """Missing cells per column. Counts real NaN *and* tokens such as '?'."""
    out = {}
    for c in df.columns:
        mask = df[c].isna()
        if not pd.api.types.is_numeric_dtype(df[c]):
            mask = mask | df[c].astype("string").str.strip().isin(MISSING_TOKENS)
        out[c] = int(mask.sum())
    return pd.Series(out, name="missing")


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def z_bounds(s: pd.Series, z: float = 3.0) -> tuple[float, float]:
    mu, sd = s.mean(), s.std(ddof=0)
    return float(mu - z * sd), float(mu + z * sd)


def outlier_summary(df: pd.DataFrame, k: float = 1.5, z: float = 3.0) -> pd.DataFrame:
    """Outlier counts per numeric column using both methods from the lecture."""
    rows = []
    for c in numeric_columns(df):
        s = df[c].dropna()
        lo_i, hi_i = iqr_bounds(s, k)
        lo_z, hi_z = z_bounds(s, z)
        rows.append(
            {
                "column": c,
                "IQR lower": round(lo_i, 2),
                "IQR upper": round(hi_i, 2),
                "IQR outliers": int(((s < lo_i) | (s > hi_i)).sum()),
                "Z lower": round(lo_z, 2),
                "Z upper": round(hi_z, 2),
                "Z outliers": int(((s < lo_z) | (s > hi_z)).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def education_order(df: pd.DataFrame) -> list[str]:
    """Ordered list of education levels (low -> high)."""
    if "education" not in df.columns:
        return []
    if "education.num" in df.columns:
        order = df.groupby("education")["education.num"].mean().sort_values().index.tolist()
        return [str(x) for x in order]
    present = set(df["education"].dropna().unique())
    return [e for e in EDUCATION_ORDER if e in present]


# --------------------------------------------------------------------------
# Step 3: cleaning
# --------------------------------------------------------------------------
@dataclass
class CleaningConfig:
    strip_text: bool = True
    tokens_to_nan: bool = True
    drop_duplicates: bool = True
    missing_strategy: str = "mode"            # "mode" | "unknown" | "drop"
    drop_columns: list = field(default_factory=lambda: ["fnlwgt"])
    outlier_method: str = "z_cap"             # see OUTLIER_METHODS
    outlier_columns: list = field(default_factory=lambda: ["age", "hours.per.week"])
    iqr_k: float = 1.5
    z_threshold: float = 3.0
    log_capital: bool = True


def clean_dataset(raw: pd.DataFrame, cfg: CleaningConfig):
    """
    Apply the cleaning steps and return (clean_df, report, bounds).

    report -> dict with counts of everything that was changed (shown in the GUI)
    bounds -> {column: (lower, upper)} used for capping (re-used by the Predict tab)
    """
    df = raw.copy()
    report: dict = {"rows_before": len(df), "cols_before": df.shape[1]}
    report["missing_before"] = int(missing_summary(df).sum())
    report["duplicates_before"] = int(df.duplicated().sum())

    # 1) inconsistent text: leading / trailing spaces ---------------------
    changed = 0
    if cfg.strip_text:
        for c in text_columns(df):
            stripped = df[c].str.strip()
            changed += int((df[c].notna() & (df[c] != stripped)).sum())
            df[c] = stripped
    report["whitespace_fixed"] = changed

    # 2) '?' and friends -> NaN -------------------------------------------
    replaced = 0
    if cfg.tokens_to_nan:
        for c in text_columns(df):
            mask = df[c].isin(MISSING_TOKENS)
            replaced += int(mask.sum())
            df.loc[mask, c] = np.nan
    report["tokens_replaced"] = replaced

    # 3) duplicates ---------------------------------------------------------
    n = len(df)
    if cfg.drop_duplicates:
        df = df.drop_duplicates()
    report["duplicates_removed"] = n - len(df)
    report["duplicates_after"] = int(df.duplicated().sum())   # exact duplicates, all columns

    # 4) drop useless columns -----------------------------------------------
    dropped = [c for c in cfg.drop_columns if c in df.columns and c != TARGET]
    df = df.drop(columns=dropped)
    report["columns_dropped"] = dropped
    # After dropping an ID-like column (fnlwgt) different people can look identical.
    # These are NOT real duplicates, so we keep them (see the note in the GUI).
    report["identical_rows_after_drop"] = int(df.duplicated().sum()) if dropped else 0

    # 5) missing values -----------------------------------------------------
    n_missing = int(df.isna().sum().sum())
    rows_with_missing = int(df.isna().any(axis=1).sum())
    n = len(df)
    if cfg.missing_strategy == "drop":
        df = df.dropna()
    else:
        for c in df.columns:
            if df[c].isna().any():
                if pd.api.types.is_numeric_dtype(df[c]):
                    df[c] = df[c].fillna(df[c].median())
                elif cfg.missing_strategy == "unknown":
                    df[c] = df[c].fillna("Unknown")
                else:  # mode
                    df[c] = df[c].fillna(df[c].mode().iloc[0])
    report["missing_cells_handled"] = n_missing
    report["rows_with_missing"] = rows_with_missing
    report["rows_dropped_missing"] = n - len(df)

    # 6) outliers -----------------------------------------------------------
    bounds: dict = {}
    outlier_counts: dict = {}
    method = cfg.outlier_method
    cols = [c for c in cfg.outlier_columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if method != "none" and cols:
        for c in cols:
            if method.startswith("iqr"):
                lo, hi = iqr_bounds(df[c], cfg.iqr_k)
            else:
                lo, hi = z_bounds(df[c], cfg.z_threshold)
            if pd.api.types.is_integer_dtype(df[c]):
                lo, hi = math.ceil(lo), math.floor(hi)
            bounds[c] = (lo, hi)
            outlier_counts[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
        if method.endswith("_cap"):
            for c in cols:
                df[c] = df[c].clip(*bounds[c])
        else:  # remove rows
            keep = pd.Series(True, index=df.index)
            for c in cols:
                keep &= df[c].between(*bounds[c])
            report["rows_dropped_outliers"] = int((~keep).sum())
            df = df[keep]
    report["outlier_method"] = method
    report["outlier_counts"] = outlier_counts

    # 7) skewed money columns -> log(1 + x) --------------------------------
    logged = []
    if cfg.log_capital:
        for c in CAPITAL_COLS:
            if c in df.columns:
                df[c] = np.log1p(df[c].clip(lower=0))
                logged.append(c)
    report["log_transformed"] = logged

    df = df.reset_index(drop=True)
    report["rows_after"] = len(df)
    report["cols_after"] = df.shape[1]
    report["missing_after"] = int(missing_summary(df).sum())
    return df, report, bounds


# --------------------------------------------------------------------------
# Binary encoding (lecture: Data Preprocessing 1, slides 26-31)
# --------------------------------------------------------------------------
class BinaryEncoder(BaseEstimator, TransformerMixin):
    """
    category -> integer id -> binary digits (one column per bit).

    Same idea as the lecture, with one addition so it is safe inside a
    train/test pipeline: id 0 is reserved for categories never seen in
    fit(), so unseen values become all-zero bits instead of crashing.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = [str(c) for c in X.columns]
        self.mappings_, self.n_bits_ = [], []
        for c in X.columns:
            cats = pd.unique(X[c].dropna())  # order of appearance
            self.mappings_.append({cat: i + 1 for i, cat in enumerate(cats)})
            self.n_bits_.append(max(1, int(math.ceil(math.log2(len(cats) + 1)))))
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = []
        for j, c in enumerate(X.columns):
            ids = X[c].map(self.mappings_[j]).fillna(0).astype(int).to_numpy()
            for bit in range(self.n_bits_[j]):
                out.append((ids >> bit) & 1)  # right shift + AND, as in the slides
        return np.column_stack(out).astype(float)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else self.columns_
        return np.array([f"{n}_bit{b}" for n, nb in zip(names, self.n_bits_) for b in range(nb)])


# --------------------------------------------------------------------------
# Preprocessing pipeline (scaling + encoding) - fitted on TRAIN only
# --------------------------------------------------------------------------
def make_scaler(name: str):
    return {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }.get(name, "passthrough")


def build_preprocessor(X: pd.DataFrame, scaler_name: str = "StandardScaler",
                       high_card_encoding: str = "binary") -> ColumnTransformer:
    num_cols = numeric_columns(X)
    cat_cols = text_columns(X)

    # 'education' is ordered -> OrdinalEncoder with an explicit order.
    # 'education.num' holds the same information, so we leave it out.
    ordinal_cols = [c for c in ["education"] if c in cat_cols]
    if ordinal_cols:
        num_cols = [c for c in num_cols if c != "education.num"]
    binary_cols = [c for c in HIGH_CARDINALITY_COLS if c in cat_cols] if high_card_encoding == "binary" else []
    onehot_cols = [c for c in cat_cols if c not in ordinal_cols + binary_cols]

    transformers = []
    if num_cols:
        transformers.append(("num", make_scaler(scaler_name), num_cols))
    if ordinal_cols:
        present = set(X["education"].dropna())
        order = [e for e in education_order(X) if e in present]
        edu_pipe = Pipeline([
            ("ordinal", OrdinalEncoder(categories=[order], handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scale", make_scaler(scaler_name)),
        ])
        transformers.append(("edu", edu_pipe, ordinal_cols))
    if onehot_cols:
        transformers.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols))
    if binary_cols:
        transformers.append(("binary", BinaryEncoder(), binary_cols))
    return ColumnTransformer(transformers, remainder="drop")


def make_model(name: str, *, balanced: bool, n_estimators: int, k: int, random_state: int):
    cw = "balanced" if balanced else None
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, class_weight=cw,
                                      n_jobs=-1, random_state=random_state)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Step 5 / 6: training and evaluation
# --------------------------------------------------------------------------
def clean_feature_names(names) -> list[str]:
    return [n.split("__", 1)[1] if "__" in n else n for n in names]


def train_models(df: pd.DataFrame, model_names: list[str], *, test_size: float = 0.2,
                 random_state: int = 42, scaler_name: str = "StandardScaler",
                 high_card_encoding: str = "binary", balanced: bool = False,
                 n_estimators: int = 200, k: int = 15, progress_cb=None) -> dict:
    X = df.drop(columns=[TARGET])
    le = LabelEncoder()                       # LabelEncoder is for the TARGET only
    y = le.fit_transform(df[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    # a small sample of the training set to measure train accuracy quickly
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X_train), size=min(5000, len(X_train)), replace=False)

    results = {}
    for i, name in enumerate(model_names):
        if progress_cb:
            progress_cb(i / len(model_names), f"Training {name} ...")
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train, scaler_name, high_card_encoding)),
            ("model", make_model(name, balanced=balanced, n_estimators=n_estimators,
                                 k=k, random_state=random_state)),
        ])
        t0 = time.time()
        pipe.fit(X_train, y_train)               # scaler/encoders learn from TRAIN only
        fit_seconds = time.time() - t0
        y_pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)

        names = clean_feature_names(pipe.named_steps["prep"].get_feature_names_out())
        model = pipe.named_steps["model"]
        importance = None
        if hasattr(model, "feature_importances_"):
            importance = pd.Series(model.feature_importances_, index=names)
        elif hasattr(model, "coef_"):
            importance = pd.Series(np.abs(model.coef_[0]), index=names)

        results[name] = {
            "pipeline": pipe,
            "metrics": {
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, proba),
                "Train accuracy": accuracy_score(y_train[idx], pipe.predict(X_train.iloc[idx])),
                "Fit time (s)": fit_seconds,
            },
            "confusion": confusion_matrix(y_test, y_pred),
            "roc": (fpr, tpr),
            "importance": importance,
        }
    if progress_cb:
        progress_cb(1.0, "Done")

    n_features = len(names)
    return {
        "models": results,
        "classes": list(le.classes_),
        "positive": str(le.classes_[1]),
        "feature_columns": list(X.columns),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features_after_encoding": n_features,
        "baseline_accuracy": float(max(np.mean(y_test == 0), np.mean(y_test == 1))),
        "settings": {
            "test_size": test_size, "random_state": random_state, "scaler": scaler_name,
            "high_card_encoding": high_card_encoding, "balanced": balanced,
        },
    }


def discuss(res: dict) -> list[str]:
    """Plain-language discussion of the results (Step 6)."""
    models = res["models"]
    table = pd.DataFrame({n: m["metrics"] for n, m in models.items()}).T
    pos = res["positive"]
    base = res["baseline_accuracy"]
    best_f1 = table["F1"].idxmax()
    best_acc = table["Accuracy"].idxmax()
    notes = []

    notes.append(
        f"**Baseline.** Always predicting the majority class gives {base:.1%} accuracy, "
        f"because the target is imbalanced. Accuracy alone is therefore not enough; "
        f"we also look at precision, recall and F1 for the minority class ({pos})."
    )
    notes.append(
        f"**Best model.** {best_f1} has the best F1 ({table.loc[best_f1, 'F1']:.3f}) and "
        f"{best_acc} has the best accuracy ({table.loc[best_acc, 'Accuracy']:.3f}). "
        f"Best ROC-AUC: {table['ROC-AUC'].idxmax()} ({table['ROC-AUC'].max():.3f})."
    )
    for n, row in table.iterrows():
        gain = row["Accuracy"] - base
        r, p = row["Recall"], row["Precision"]
        side = ("misses many people who earn " + pos) if r < p else ("raises more false alarms for " + pos)
        gap = row["Train accuracy"] - row["Accuracy"]
        fit = ("There is a clear gap between train and test accuracy "
               f"({row['Train accuracy']:.3f} vs {row['Accuracy']:.3f}), a sign of overfitting."
               if gap > 0.05 else
               "Train and test accuracy are close, so the model generalises well.")
        notes.append(
            f"**{n}.** {gain:+.1%} accuracy vs the baseline; recall {r:.2f} and precision {p:.2f} for {pos}, "
            f"so it {side}. {fit}"
        )
    if not res["settings"]["balanced"]:
        notes.append(
            "**Idea to improve recall.** Re-train with *class weight = balanced* (Step 5). "
            "It usually raises recall for the minority class at the cost of some precision."
        )
    notes.append(
        "**Why the pipeline matters.** Scalers and encoders were fitted on the training split only "
        "and then applied to the test split, so the test results are not inflated by data leakage."
    )
    return notes
