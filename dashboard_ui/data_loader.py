"""Data loading, notebook metric/SHAP extraction, and existing inventory helpers."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Existing project inventory optimization constants (from notebooks/03 & 04)
LEAD_TIME_DAYS = 7
SERVICE_LEVEL = 0.95
Z_SCORE_95 = 1.645
NEAR_ROP_BUFFER = 1.15


def get_project_root() -> Path:
    """Resolve repository root containing data/, models/, and notebooks/."""
    here = Path(__file__).resolve().parent.parent
    if (here / "data").exists():
        return here
    cwd = Path.cwd()
    if (cwd / "data").exists():
        return cwd
    if (cwd.parent / "data").exists():
        return cwd.parent
    return here


def _resolve_data_dir(subpath: str) -> Path:
    root = get_project_root()
    primary = root / "data" / subpath
    if primary.exists():
        return primary
    fallback = root / "dashboards" / "data" / subpath
    return fallback


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Find the first matching column name containing any candidate substring."""
    if df.empty:
        return None
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        for lower_name, real_name in cols_lower.items():
            if cand in lower_name:
                return real_name
    return None


@st.cache_data(show_spinner=False)
def load_processed_csv(name: str) -> pd.DataFrame:
    """Load a processed CSV gracefully; returns empty DataFrame if missing."""
    path = _resolve_data_dir("processed") / name
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if df.index.name and df.index.name.lower() not in ("", "unnamed: 0"):
            df = df.reset_index()
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_raw_simulation() -> pd.DataFrame:
    """Load raw/simulation.csv containing lead_time_demand, safety_stock, and historical stats."""
    path = _resolve_data_dir("raw") / "simulation.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(
            path,
            usecols=[
                "date",
                "store",
                "item",
                "predicted_demand",
                "historical_mean",
                "demand_std",
                "lead_time_demand",
                "safety_stock",
                "reorder_point",
                "calculated_initial_inventory",
            ],
        )
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["store"] = df["store"].astype("int16")
        df["item"] = df["item"].astype("int16")
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_inventory_simulation() -> pd.DataFrame:
    """Load processed inventory_simulation.csv enriched with raw simulation parameters."""
    sim = load_processed_csv("inventory_simulation.csv")
    if sim.empty:
        return sim

    date_col = find_column(sim, ["date"])
    if date_col:
        sim[date_col] = pd.to_datetime(sim[date_col], errors="coerce")
    if "arrival_date" in sim.columns:
        sim["arrival_date"] = pd.to_datetime(sim["arrival_date"], errors="coerce")

    raw_sim = load_raw_simulation()
    if not raw_sim.empty and all(c in sim.columns for c in ["date", "store", "item"]):
        sim["store"] = sim["store"].astype("int16")
        sim["item"] = sim["item"].astype("int16")
        extra_cols = [
            "date",
            "store",
            "item",
            "historical_mean",
            "demand_std",
            "lead_time_demand",
            "safety_stock",
        ]
        sim = sim.merge(raw_sim[extra_cols], on=["date", "store", "item"], how="left")
    return sim


@st.cache_data(show_spinner=False)
def load_historical_sales() -> pd.DataFrame:
    """Load actual historical sales from data/raw/train.csv with compact dtypes."""
    path = _resolve_data_dir("raw") / "train.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(
            path,
            dtype={"store": "int16", "item": "int16", "sales": "int32"},
            parse_dates=["date"],
        )
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_recommended_orders() -> pd.DataFrame:
    """Load processed recommended_orders.csv with parsed dates."""
    df = load_processed_csv("recommended_orders.csv")
    if df.empty:
        return df
    for col in ("date", "arrival_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def classify_stock_status(df: pd.DataFrame) -> pd.Series:
    """
    Classify stock status using the project's existing inventory_position & reorder_point logic:
      - Low Stock:    inventory_position < reorder_point (triggers replenishment order)
      - Near Reorder: reorder_point <= inventory_position <= 1.15 * reorder_point
      - Healthy Stock: inventory_position > 1.15 * reorder_point
    """
    if df.empty or "inventory_position" not in df.columns or "reorder_point" not in df.columns:
        return pd.Series(dtype="object")

    pos = df["inventory_position"]
    rop = df["reorder_point"]
    conditions = [
        pos < rop,
        (pos >= rop) & (pos <= rop * NEAR_ROP_BUFFER),
    ]
    choices = ["Low Stock", "Near Reorder"]
    return pd.Series(np.select(conditions, choices, default="Healthy Stock"), index=df.index)


@st.cache_data(show_spinner=False)
def extract_notebook_model_metrics() -> pd.DataFrame:
    """
    Parse real model evaluation outputs directly from project notebooks
    (02_Model_Training_and_Featuer_Engineering.ipynb and
     03_Model_Training_Shap_Analysis_And_Inventory_Optimization.ipynb).
    Returns an empty DataFrame if notebooks are unavailable.
    """
    root = get_project_root()
    notebooks = [
        ("Production Pipeline (Notebook 03)", root / "notebooks" / "03_Model_Training_Shap_Analysis_And_Inventory_Optimization.ipynb"),
        ("Tuning Pipeline (Notebook 02)", root / "notebooks" / "02_Model_Training_and_Featuer_Engineering.ipynb"),
    ]
    rows: list[dict[str, Any]] = []

    for pipeline_name, nb_path in notebooks:
        if not nb_path.exists():
            nb_path = root / "dashboards" / "notebooks" / nb_path.name
        if not nb_path.exists():
            continue
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", []))
            outs_text = "\n".join(
                "".join(o.get("text", [])) for o in cell.get("outputs", []) if "text" in o
            )
            if not outs_text.strip():
                continue

            # 1. Baseline Lag-7
            if "pred_baseline" in src and "MSE:" in outs_text and "MAE:" in outs_text:
                m_rmse = re.search(r"MSE:\s*([0-9.]+)", outs_text)
                m_mae = re.search(r"MAE:\s*([0-9.]+)", outs_text)
                if m_rmse and m_mae:
                    rows.append({
                        "Pipeline": pipeline_name,
                        "Model": "Baseline (Lag-7)",
                        "Split": "Validation (2017)",
                        "RMSE": float(m_rmse.group(1)),
                        "MAE": float(m_mae.group(1)),
                        "R2": np.nan,
                        "MAPE_Pct": np.nan,
                        "Train_RMSE": np.nan,
                        "Train_MAE": np.nan,
                        "Train_R2": np.nan,
                    })

            # 2. XGBoost (One-Hot Encoded)
            if "y_valid_pred" in src and "R²" in outs_text:
                m_mae = re.search(r"MAE\s*:\s*([0-9.]+)", outs_text)
                m_rmse = re.search(r"RMSE\s*:\s*([0-9.]+)", outs_text)
                m_r2 = re.search(r"R²\s*:\s*([0-9.]+)", outs_text)
                m_mape = re.search(r"MAPE\s*:\s*([0-9.]+)", outs_text)
                if m_mae and m_rmse:
                    rows.append({
                        "Pipeline": pipeline_name,
                        "Model": "XGBoost (OHE)",
                        "Split": "Validation (2017)",
                        "RMSE": float(m_rmse.group(1)),
                        "MAE": float(m_mae.group(1)),
                        "R2": float(m_r2.group(1)) if m_r2 else np.nan,
                        "MAPE_Pct": float(m_mape.group(1)) * 100.0 if m_mape else np.nan,
                        "Train_RMSE": np.nan,
                        "Train_MAE": np.nan,
                        "Train_R2": np.nan,
                    })

            # 3. XGBoost & LightGBM comparison block
            if "models = {" in src and "Valid MAE" in outs_text:
                for model_name in ("XGBoost", "LightGBM"):
                    pattern = (
                        rf"{model_name}\s+"
                        r"Train MAE\s*:\s*([0-9.]+)\s+"
                        r"Train RMSE\s*:\s*([0-9.]+)\s+"
                        r"Train R2\s*:\s*([0-9.]+)\s+"
                        r"Train MAPE\s*:\s*[0-9.]+\s+"
                        r"Valid MAE\s*:\s*([0-9.]+)\s+"
                        r"Valid RMSE\s*:\s*([0-9.]+)\s+"
                        r"Valid R2\s*:\s*([0-9.]+)\s+"
                        r"Valid MAPE\s*:\s*([0-9.]+)"
                    )
                    m = re.search(pattern, outs_text)
                    if m:
                        rows.append({
                            "Pipeline": pipeline_name,
                            "Model": model_name,
                            "Split": "Validation (2017)",
                            "Train_MAE": float(m.group(1)),
                            "Train_RMSE": float(m.group(2)),
                            "Train_R2": float(m.group(3)),
                            "MAE": float(m.group(4)),
                            "RMSE": float(m.group(5)),
                            "R2": float(m.group(6)),
                            "MAPE_Pct": float(m.group(7)),
                        })

            # 4. Tuned XGBoost
            if "Tuned XGBoost" in outs_text:
                m_mae = re.search(r"Validation MAE\s*:\s*([0-9.]+)", outs_text)
                m_rmse = re.search(r"Validation RMSE\s*:\s*([0-9.]+)", outs_text)
                if m_mae and m_rmse:
                    rows.append({
                        "Pipeline": pipeline_name,
                        "Model": "XGBoost (Tuned)",
                        "Split": "Validation (2017)",
                        "RMSE": float(m_rmse.group(1)),
                        "MAE": float(m_mae.group(1)),
                        "R2": np.nan,
                        "MAPE_Pct": np.nan,
                        "Train_RMSE": np.nan,
                        "Train_MAE": np.nan,
                        "Train_R2": np.nan,
                    })

    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def extract_notebook_shap_plots() -> dict[str, bytes]:
    """
    Extract genuine SHAP visualization PNGs saved in
    notebooks/03_Model_Training_Shap_Analysis_And_Inventory_Optimization.ipynb.
    """
    root = get_project_root()
    nb_path = root / "notebooks" / "03_Model_Training_Shap_Analysis_And_Inventory_Optimization.ipynb"
    if not nb_path.exists():
        nb_path = root / "dashboards" / "notebooks" / nb_path.name
    if not nb_path.exists():
        return {}

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    plots: dict[str, bytes] = {}
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if "shap." not in src:
            continue
        for out in cell.get("outputs", []):
            b64 = out.get("data", {}).get("image/png")
            if not b64:
                continue
            img_bytes = base64.b64decode(b64)
            if "shap_values_ohe" in src and 'plot_type="bar"' in src:
                plots["ohe_bar"] = img_bytes
            elif "shap_values_ohe" in src:
                plots["ohe_beeswarm"] = img_bytes
            elif "shap.plots.waterfall" in src:
                plots["waterfall"] = img_bytes
            elif 'plot_type="bar"' in src:
                plots["bar"] = img_bytes
            elif "shap.summary_plot" in src:
                plots["beeswarm"] = img_bytes
    return plots


@st.cache_data(show_spinner=False)
def compute_empirical_feature_correlations(sample_rows: int = 120_000) -> pd.DataFrame:
    """
    Compute real Pearson correlation of the 15 model features from train.csv
    against target sales on the 2017 validation year (or latest available rows).
    """
    train = load_historical_sales()
    if train.empty:
        return pd.DataFrame()

    df = train.sort_values(["store", "item", "date"]).copy()
    grp = df.groupby(["store", "item"])["sales"]
    df["lag_1"] = grp.shift(1)
    df["lag_7"] = grp.shift(7)
    df["lag_14"] = grp.shift(14)
    df["lag_28"] = grp.shift(28)
    shifted = grp.shift(1)
    df["rolling_mean_7"] = shifted.groupby([df["store"], df["item"]]).transform(lambda s: s.rolling(7).mean())
    df["rolling_mean_28"] = shifted.groupby([df["store"], df["item"]]).transform(lambda s: s.rolling(28).mean())
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week.astype("int32")
    df["day"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int8")

    valid = df.dropna()
    if len(valid) > sample_rows:
        valid = valid.sample(sample_rows, random_state=42)

    features = [
        "rolling_mean_7",
        "rolling_mean_28",
        "lag_7",
        "lag_14",
        "lag_28",
        "lag_1",
        "day_of_week",
        "is_weekend",
        "month",
        "week",
        "quarter",
        "day",
        "store",
        "item",
        "year",
    ]
    non_const = [f for f in features if valid[f].std() > 0]
    corr = valid[non_const].corrwith(valid["sales"]).dropna().reset_index()
    corr.columns = ["Feature", "Correlation"]
    corr["Abs_Correlation"] = corr["Correlation"].abs()
    return corr.sort_values("Abs_Correlation", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def compute_validation_baseline_and_optional_xgb(
    stores: tuple[int, ...],
    items: tuple[int, ...],
) -> tuple[pd.DataFrame, bool]:
    """
    Compute actual 2017 validation sales vs Lag-7 baseline predictions on real train.csv data.
    If xgboost is installed and models/my_model.pkl can be loaded, also compute live XGBoost predictions.
    Returns (df_daily_or_detail, has_xgb_predictions).
    """
    train = load_historical_sales()
    if train.empty:
        return pd.DataFrame(), False

    sub = train.copy()
    if stores:
        sub = sub[sub["store"].isin(stores)]
    if items:
        sub = sub[sub["item"].isin(items)]
    if sub.empty:
        return pd.DataFrame(), False

    sub = sub.sort_values(["store", "item", "date"]).copy()
    grp = sub.groupby(["store", "item"])["sales"]
    sub["lag_1"] = grp.shift(1)
    sub["lag_7"] = grp.shift(7)
    sub["lag_14"] = grp.shift(14)
    sub["lag_28"] = grp.shift(28)
    shifted = grp.shift(1)
    sub["rolling_mean_7"] = shifted.groupby([sub["store"], sub["item"]]).transform(lambda s: s.rolling(7).mean())
    sub["rolling_mean_28"] = shifted.groupby([sub["store"], sub["item"]]).transform(lambda s: s.rolling(28).mean())

    valid = sub[sub["date"] >= "2017-01-01"].dropna(subset=["lag_7"]).copy()
    if valid.empty:
        return pd.DataFrame(), False

    valid["baseline_pred"] = valid["lag_7"].astype(float)

    # Try loading deployed XGBoost model if xgboost is available in runtime
    has_xgb = False
    root = get_project_root()
    model_path = root / "models" / "my_model.pkl"
    if not model_path.exists():
        model_path = root / "dashboards" / "models" / "my_model.pkl"

    if model_path.exists():
        try:
            import pickle
            import xgboost  # noqa: F401

            with open(model_path, "rb") as f:
                xgb_model = pickle.load(f)

            valid_xgb = valid.dropna(
                subset=["lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]
            ).copy()
            valid_xgb["year"] = valid_xgb["date"].dt.year
            valid_xgb["month"] = valid_xgb["date"].dt.month
            valid_xgb["week"] = valid_xgb["date"].dt.isocalendar().week.astype("int32")
            valid_xgb["day"] = valid_xgb["date"].dt.day
            valid_xgb["day_of_week"] = valid_xgb["date"].dt.dayofweek
            valid_xgb["quarter"] = valid_xgb["date"].dt.quarter
            valid_xgb["is_weekend"] = valid_xgb["day_of_week"].isin([5, 6]).astype("int8")

            feat_cols = list(getattr(xgb_model, "feature_names_in_", [
                "store", "item", "year", "month", "week", "day", "day_of_week",
                "quarter", "is_weekend", "lag_1", "lag_7", "lag_14", "lag_28",
                "rolling_mean_7", "rolling_mean_28",
            ]))
            valid_xgb["xgb_pred"] = xgb_model.predict(valid_xgb[feat_cols])
            valid = valid_xgb
            has_xgb = True
        except Exception:
            has_xgb = False

    return valid, has_xgb


def check_xgb_model_status() -> dict[str, Any]:
    """Return metadata about models/my_model.pkl without crashing if xgboost isn't installed."""
    root = get_project_root()
    model_path = root / "models" / "my_model.pkl"
    if not model_path.exists():
        model_path = root / "dashboards" / "models" / "my_model.pkl"

    info: dict[str, Any] = {
        "exists": model_path.exists(),
        "path": str(model_path),
        "size_kb": round(model_path.stat().st_size / 1024, 1) if model_path.exists() else 0.0,
        "loadable": False,
        "model_type": "XGBRegressor (Pickle)",
        "features": [
            "store", "item", "year", "month", "week", "day", "day_of_week",
            "quarter", "is_weekend", "lag_1", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_28",
        ],
    }
    if model_path.exists():
        try:
            import pickle
            import xgboost  # noqa: F401

            with open(model_path, "rb") as f:
                m = pickle.load(f)
            info["loadable"] = True
            info["model_type"] = type(m).__name__
            if hasattr(m, "feature_names_in_"):
                info["features"] = list(m.feature_names_in_)
        except Exception as exc:
            info["load_error"] = str(exc)
    return info
