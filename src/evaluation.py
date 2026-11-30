"""Metrics and residual diagnostics shared by every notebook."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
TABLES = ROOT / "outputs" / "tables"
PREDICTIONS = METRICS / "predictions"


def regression_metrics(y, p) -> dict:
    """MAE, RMSE, R^2 (out-of-sample, 1 - SSE/SST around the evaluation mean),
    MAPE and mean bias (actual - predicted; positive = under-prediction)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MAPE_%": float(np.mean(np.abs((y - p) / y)) * 100),
        "Bias": float(np.mean(y - p)),
    }


def residual_tests(resid, exog=None) -> dict:
    """Durbin-Watson, Ljung-Box (lag 7) and, if exog given, Breusch-Pagan."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson

    resid = np.asarray(resid, dtype=float)
    out = {
        "durbin_watson": float(durbin_watson(resid)),
        "lag1_autocorr": float(pd.Series(resid).autocorr(1)),
        "ljung_box_lag7_p": float(acorr_ljungbox(resid, lags=[7])["lb_pvalue"].iloc[0]),
    }
    if exog is not None:
        lm, lm_p, _, _ = het_breuschpagan(resid, exog)
        out["breusch_pagan_p"] = float(lm_p)
    return out


def save_json(obj, name: str):
    METRICS.mkdir(parents=True, exist_ok=True)
    with open(METRICS / f"{name}.json", "w") as fh:
        json.dump(obj, fh, indent=2, default=float)


def load_json(name: str):
    with open(METRICS / f"{name}.json") as fh:
        return json.load(fh)


def save_predictions(name: str, frame: pd.DataFrame):
    """Persist test-period predictions so notebook 05 compares like with like."""
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PREDICTIONS / f"{name}.csv", index=False)


def load_predictions(name: str) -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS / f"{name}.csv", parse_dates=["date"])


def save_table(df: pd.DataFrame, name: str, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)
    try:
        md = df.to_markdown(index=index, floatfmt=".3f")
        (TABLES / f"{name}.md").write_text(md + "\n")
    except ImportError:
        pass
