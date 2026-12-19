"""Train XGBoost direction classifiers per (symbol, horizon)."""
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, brier_score_loss

from finvest.config import BASE_DIR
from finvest.database import get_connection
from finvest.models.features import build_features, list_feature_columns

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1d", "7d", "30d"]
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
MIN_TRAIN_ROWS = 300
RANDOM_STATE = 42


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_training_data(symbol: str, horizon: str) -> pd.DataFrame:
    feats = build_features(symbol)
    if feats.empty:
        return pd.DataFrame()

    conn = get_connection()
    targets = pd.read_sql_query(
        f"SELECT date, direction_{horizon} FROM forward_returns WHERE symbol = ? ORDER BY date",
        conn, params=(symbol,),
    )
    conn.close()
    if targets.empty:
        return pd.DataFrame()

    targets["date"] = pd.to_datetime(targets["date"])
    targets = targets.set_index("date")
    target_col = f"direction_{horizon}"

    merged = feats.join(targets[[target_col]], how="inner")
    merged = merged.dropna(subset=[target_col])
    merged[target_col] = merged[target_col].astype(int)
    return merged


def _feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in list_feature_columns() if c in df.columns]
    X = df[cols].copy()
    drop = [c for c in X.columns if X[c].isna().all() or X[c].nunique(dropna=True) <= 1]
    if drop:
        logger.info("Dropping constant/all-NaN features: %s", drop)
        X = X.drop(columns=drop)
    return X


def _time_split(df: pd.DataFrame, gap: int = 0):
    """Chronological 70/15/15 split, with `gap` rows skipped between train/val
    and between val/test so forward-looking targets don't leak."""
    n = len(df)
    usable = n - 2 * gap
    train_end = int(usable * TRAIN_SPLIT)
    val_end = train_end + int(usable * VAL_SPLIT)

    train = df.iloc[:train_end]
    val = df.iloc[train_end + gap : val_end + gap]
    test = df.iloc[val_end + 2 * gap :]
    return train, val, test


def train_one(symbol: str, horizon: str) -> dict:
    target_col = f"direction_{horizon}"
    result = {
        "symbol": symbol, "horizon": horizon,
        "train_rows": 0, "val_rows": 0, "test_rows": 0,
        "val_accuracy": None, "val_brier": None, "val_baseline": None,
        "version": None, "error": None,
    }

    try:
        data = _load_training_data(symbol, horizon)
        if data.empty:
            result["error"] = "no data"
            return result
        if len(data) < MIN_TRAIN_ROWS:
            result["error"] = f"only {len(data)} rows (need >= {MIN_TRAIN_ROWS})"
            return result

        # Defensive dedup — some joins can introduce duplicate dates
        dup_count = int(data.index.duplicated().sum())
        if dup_count:
            logger.warning("Dropping %d duplicate-date rows in %s %s",
                           dup_count, symbol, horizon)
            data = data[~data.index.duplicated(keep="first")]

        horizon_days = int(horizon.replace("d", ""))

        # Split `data` positionally FIRST — then derive X/y from the same slice.
        # This guarantees X_train/y_train always have identical length.
        data_train, data_val, data_test = _time_split(data, gap=horizon_days)

        X_train = _feature_matrix(data_train)
        X_val = _feature_matrix(data_val)
        y_train = data_train[target_col]
        y_val = data_val[target_col]

        # Explicit length guards — fail loudly if anything is still off
        if len(X_train) != len(y_train):
            raise ValueError(f"X_train/y_train mismatch: {len(X_train)} vs {len(y_train)}")
        if len(X_val) != len(y_val):
            raise ValueError(f"X_val/y_val mismatch: {len(X_val)} vs {len(y_val)}")

        result["train_rows"] = len(X_train)
        result["val_rows"] = len(X_val)
        result["test_rows"] = len(data_test)

        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.7,
            min_child_weight=10,
            reg_alpha=1.0,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=2,
            tree_method="hist",
            early_stopping_rounds=20,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        result["val_accuracy"] = float(accuracy_score(y_val, val_preds))
        result["val_brier"] = float(brier_score_loss(y_val, val_probs))
        result["val_baseline"] = float(max(y_val.mean(), 1 - y_val.mean()))
                # Store the base rate — this is the *correct* decision threshold,
        # not 0.5. A stock that goes up 51.5% of the time needs a threshold
        # of 0.515, not 0.50.
        result["base_rate"] = float(y_val.mean())

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        version = f"{symbol}_{horizon}_{ts}"
        model_path = ARTIFACTS_DIR / f"{version}.json"
        model.save_model(str(model_path))

        meta_path = ARTIFACTS_DIR / f"{version}.meta.json"
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump({
                "symbol": symbol, "horizon": horizon,
                "features": list(X_train.columns),
                "train_period": [str(X_train.index.min().date()), str(X_train.index.max().date())],
                "val_period": [str(X_val.index.min().date()), str(X_val.index.max().date())],
                "test_period": [str(data_test.index.min().date()), str(data_test.index.max().date())] if len(data_test) else ["", ""],
                "base_rate": result["base_rate"],
            }, fh, indent=2)

        result["version"] = version
        result["features"] = list(X_train.columns)

        conn = get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO model_versions
               (version, horizon, trained_at,
                train_start, train_end, val_start, val_end,
                train_samples, val_samples,
                val_accuracy, val_brier, val_baseline,
                features_used, hyperparams, artifact_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                version, horizon, _now(),
                str(X_train.index.min().date()), str(X_train.index.max().date()),
                str(X_val.index.min().date()), str(X_val.index.max().date()),
                len(X_train), len(X_val),
                result["val_accuracy"], result["val_brier"], result["val_baseline"],
                json.dumps(list(X_train.columns)),
                                json.dumps({
                    "n_estimators": 100, "max_depth": 2, "learning_rate": 0.03,
                    "base_rate": float(y_val.mean()),
                }),
                str(model_path),
            ),
        )
        conn.commit()
        conn.close()

        logger.info("Trained %s %s: train=%d val=%d val_acc=%.3f brier=%.3f baseline=%.3f",
                    symbol, horizon, len(X_train), len(X_val),
                    result["val_accuracy"], result["val_brier"], result["val_baseline"])
    except Exception as e:
        logger.exception("Training failed for %s %s: %s", symbol, horizon, e)
        result["error"] = str(e)

    return result


def train_symbol(symbol: str) -> list[dict]:
    results = []
    for h in HORIZONS:
        results.append(train_one(symbol, h))
    return results


def train_all() -> list[dict]:
    from finvest.database import list_companies
    results = []
    for c in list_companies():
        logger.info("Training %s", c["symbol"])
        results.extend(train_symbol(c["symbol"]))
    return results