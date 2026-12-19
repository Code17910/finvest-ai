"""Generate predictions using the latest trained model per (symbol, horizon)."""
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

from finvest.database import get_connection
from finvest.models.features import build_features

logger = logging.getLogger(__name__)

HORIZONS = ["1d", "7d", "30d"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _latest_model(symbol: str, horizon: str):
    conn = get_connection()
    row = conn.execute(
        """SELECT version, artifact_path, features_used FROM model_versions
           WHERE version LIKE ? AND horizon = ?
           ORDER BY trained_at DESC LIMIT 1""",
        (f"{symbol}_%", horizon),
    ).fetchone()
    conn.close()
    if not row:
        return None
    try:
        feats = json.loads(row["features_used"]) if row["features_used"] else []
    except Exception:
        feats = []
    return {"version": row["version"], "path": row["artifact_path"], "features": feats}


def _direction_label(prob: float, base_rate: float = 0.5, margin: float = 0.05) -> str:
    """Classify probability using base rate ± margin (asymmetric bands).
    A model trained on data where 53% of days were 'up' should treat 0.53
    as neutral, not 0.50."""
    if prob >= base_rate + margin:
        return "bullish"
    if prob <= base_rate - margin:
        return "bearish"
    return "neutral"

def predict_symbol(symbol: str) -> list[dict]:
    feats = build_features(symbol)
    if feats.empty:
        logger.warning("No features for %s", symbol)
        return []

    core = [c for c in ("sma_200", "beta_60d", "rsi_14") if c in feats.columns]
    usable = feats.dropna(subset=core) if core else feats
    if usable.empty:
        logger.warning("No usable feature rows for %s", symbol)
        return []
    latest_row = usable.iloc[-1]
    prediction_date = usable.index[-1].strftime("%Y-%m-%d")

    results = []
    conn = get_connection()
    for h in HORIZONS:
        m = _latest_model(symbol, h)
        base_rate_for_h = 0.5
        try:
            # base_rate was saved in hyperparams JSON at train time
            conn2 = get_connection()
            hp_row = conn2.execute(
                "SELECT hyperparams FROM model_versions WHERE version = ?",
                (m["version"],),
            ).fetchone()
            conn2.close()
            if hp_row and hp_row["hyperparams"]:
                hp = json.loads(hp_row["hyperparams"])
                base_rate_for_h = float(hp.get("base_rate", 0.5))
        except Exception:
            pass
        if not m:
            logger.warning("No model for %s %s", symbol, h)
            continue
        try:
            model = xgb.XGBClassifier()
            model.load_model(m["path"])
            feature_values = {c: latest_row[c] for c in m["features"] if c in latest_row.index}
            X = pd.DataFrame([feature_values], columns=m["features"])
            raw_prob = float(model.predict_proba(X)[0, 1])
            # Cap to [0.10, 0.90] — a model trained on 1700 rows of a single
            # stock cannot legitimately claim 99% confidence.
            prob_up = max(0.10, min(0.90, raw_prob))
            if prob_up != raw_prob:
                logger.info("Capped %s %s prob_up %.3f → %.3f",
                            symbol, h, raw_prob, prob_up)
            prob_down = 1.0 - prob_up
            confidence = abs(prob_up - 0.5) * 2

            direction = _direction_label(prob_up)
            conn.execute(
                """INSERT INTO predictions
                   (symbol, prediction_date, horizon, direction,
                    probability_up, probability_down, confidence,
                    model_version, feature_snapshot, predicted_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    symbol, prediction_date, h, direction,
                    prob_up, prob_down, confidence,
                    m["version"],
                    json.dumps({k: _clean(v) for k, v in feature_values.items()}),
                    _now(),
                ),
            )
            results.append({
                "symbol": symbol, "horizon": h, "date": prediction_date,
                "direction": direction, "prob_up": prob_up,
                "prob_down": prob_down, "confidence": confidence,
                "version": m["version"],
            })
        except Exception as e:
            logger.exception("Prediction failed for %s %s: %s", symbol, h, e)
    conn.commit()
    conn.close()
    return results


def _clean(v):
    if v is None:
        return None
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return v


def predict_all() -> list[dict]:
    from finvest.database import list_companies
    results = []
    for c in list_companies():
        results.extend(predict_symbol(c["symbol"]))
    return results