"""Walk-forward training and evaluation (pre-registered in ``ml.walk_forward``).

* Examples: one per scanner signal; label = triple barrier (target before stop within the
  horizon) from ``backtest.signal_study``; MFE/MAE in ATR for quantile regression.
  Signals whose label window extends past the data are dropped.
* Folds: calendar test years; training = all earlier signals whose label window ends at
  least ``embargo_sessions`` before the test start (purge + embargo). Never shuffled.
* Inside a training window: the first (1 - calibration_frac) fits the model (hyper-
  parameters chosen by time-ordered inner CV on that part only), the last part - after
  another purge gap - calibrates probabilities (isotonic when large enough, else Platt).
* LightGBM and logistic regression go through the identical pipeline.
* The holdout (from ``holdout_start``) is never touched here.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config
from swing.models.features import CATEGORICAL

log = logging.getLogger("swing.models")
warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")


# ---------------------------------------------------------------- dataset
def make_dataset(study: pd.DataFrame, features: pd.DataFrame, signals: pd.DataFrame,
                 sessions: list[date], cfg: Config) -> pd.DataFrame:
    """Join features (row-aligned with ``signals``) to study outcomes on (date, symbol, setup)."""
    key = signals[["date", "symbol", "setup"]].reset_index(drop=True)
    f = pd.concat([key, features.drop(columns=["setup"]).reset_index(drop=True)], axis=1)
    st = study.assign(date=pd.to_datetime(study["date"]))
    ds = f.assign(date=pd.to_datetime(f["date"])).merge(
        st[["date", "symbol", "setup", "label", "r_net", "ret_net", "mfe_atr", "mae_atr", "exit_reason", "sessions"]],
        on=["date", "symbol", "setup"], how="inner")
    horizon = int(cfg["ml"]["label"]["horizon_sessions"])
    sess = pd.to_datetime(pd.Series(sessions))
    last_complete = sess.iloc[-(horizon + 2)]                       # label window fully inside the data
    ds = ds[ds["date"] <= last_complete]
    return ds.sort_values(["date", "symbol", "setup"]).reset_index(drop=True)


def feature_columns(ds: pd.DataFrame) -> list[str]:
    drop = {"date", "symbol", "label", "r_net", "ret_net", "mfe_atr", "mae_atr", "exit_reason", "sessions", "fold"}
    return [c for c in ds.columns if c not in drop]


def _session_offset(sessions: pd.DatetimeIndex, d: pd.Timestamp, n: int) -> pd.Timestamp:
    i = sessions.searchsorted(d)
    return sessions[max(i - n, 0)]


@dataclass
class Fold:
    year: int
    train_end: pd.Timestamp      # last signal date allowed in training (after purge + embargo)
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(sessions: list[date], cfg: Config) -> list[Fold]:
    wf, v = cfg["ml"]["walk_forward"], cfg["ml"]["validation"]
    gap = int(cfg["ml"]["label"]["horizon_sessions"]) + int(v["embargo_sessions"])
    sess = pd.DatetimeIndex(pd.to_datetime(sessions))
    hold = pd.Timestamp(wf["holdout_start"])
    folds = []
    for y in wf["test_folds"]:
        ts, te = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), hold - pd.Timedelta(days=1))
        if ts >= hold:
            continue
        folds.append(Fold(int(y), _session_offset(sess, ts, gap), ts, te))
    return folds


# ---------------------------------------------------------------- models
def _lgbm(params: dict, seed: int):
    import lightgbm as lgb

    return lgb.LGBMClassifier(objective="binary", random_state=seed, verbose=-1, n_jobs=-1, **params)


def _logit(C: float, num: list[str], cat: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                              StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=C, max_iter=2000))])


def _prep_lgbm(X: pd.DataFrame, cats: dict[str, list]) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=cats[c])
    return X


def _inner_splits(dates: pd.Series, sess: pd.DatetimeIndex, k: int, gap: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding time-ordered splits with a purge gap (by signal date)."""
    u = np.sort(dates.unique())
    out = []
    for i in range(1, k + 1):
        cut = u[int(len(u) * i / (k + 1))]
        val_end = u[int(len(u) * (i + 1) / (k + 1)) - 1]
        train_end = _session_offset(sess, pd.Timestamp(cut), gap)
        tr = np.flatnonzero((dates <= train_end).to_numpy())
        va = np.flatnonzero(((dates >= cut) & (dates <= val_end)).to_numpy())
        if len(tr) > 100 and len(va) > 50:
            out.append((tr, va))
    return out


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _calibrator(p: np.ndarray, y: np.ndarray, cfg: Config):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if cfg["ml"]["calibration"] == "isotonic" and len(y) >= int(cfg["ml"]["calibration_min_samples_isotonic"]):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        return ("isotonic", iso.predict)
    lr = LogisticRegression().fit(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1), y)
    return ("platt", lambda q: lr.predict_proba(np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1])


@dataclass
class FittedModel:
    kind: str
    model: object
    calibrate: object
    calibration: str
    params: dict
    cats: dict
    features: list[str]
    num: list[str]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        raw = (self.model.predict_proba(_prep_lgbm(X, self.cats))[:, 1] if self.kind == "lgbm"
               else self.model.predict_proba(X)[:, 1])
        return np.clip(self.calibrate(raw), 0.0, 1.0)


def fit_model(kind: str, train: pd.DataFrame, sessions: list[date], cfg: Config, seed: int) -> FittedModel:
    """Tune (inner CV on the fit part only), fit, and calibrate on the last part of ``train``."""
    ml = cfg["ml"]
    feats = feature_columns(train)
    num = [c for c in feats if c not in CATEGORICAL]
    cats = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
    sess = pd.DatetimeIndex(pd.to_datetime(sessions))
    gap = int(ml["label"]["horizon_sessions"]) + int(ml["validation"]["embargo_sessions"])
    u = np.sort(train["date"].unique())
    cal_start = pd.Timestamp(u[int(len(u) * (1 - float(ml["walk_forward"]["calibration_frac"])))])
    fit_end = _session_offset(sess, cal_start, gap)
    fit, cal = train[train["date"] <= fit_end], train[train["date"] >= cal_start]
    Xf, yf = fit[feats], fit["label"].to_numpy()
    splits = _inner_splits(fit["date"], sess, int(ml["validation"]["inner_cv_folds"]), gap)
    rng = np.random.default_rng(seed)
    if kind == "lgbm":
        space = {k: list(v) for k, v in ml["tuning"]["lightgbm_space"].items()}
        cands = [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(int(ml["tuning"]["n_iter"]))]
        for c in cands:
            c["subsample_freq"] = 1
    else:
        cands = [{"C": C} for C in (0.01, 0.1, 1.0)]
    best, best_score = None, np.inf
    Xfl = _prep_lgbm(Xf, cats)
    for c in cands:
        scores = []
        for tr, va in splits:
            if kind == "lgbm":
                m = _lgbm(c, seed).fit(Xfl.iloc[tr], yf[tr])
                p = m.predict_proba(Xfl.iloc[va])[:, 1]
            else:
                m = _logit(c["C"], num, CATEGORICAL).fit(Xf.iloc[tr], yf[tr])
                p = m.predict_proba(Xf.iloc[va])[:, 1]
            scores.append(_logloss(yf[va], p))
        s = float(np.mean(scores)) if scores else np.inf
        if s < best_score:
            best, best_score = c, s
    model = _lgbm(best, seed).fit(Xfl, yf) if kind == "lgbm" else _logit(best["C"], num, CATEGORICAL).fit(Xf, yf)
    raw_cal = (model.predict_proba(_prep_lgbm(cal[feats], cats))[:, 1] if kind == "lgbm"
               else model.predict_proba(cal[feats])[:, 1])
    name, fn = _calibrator(raw_cal, cal["label"].to_numpy(), cfg)
    return FittedModel(kind, model, fn, name, best | {"inner_cv_logloss": best_score}, cats, feats, num)


def fit_quantiles(train: pd.DataFrame, cfg: Config, seed: int) -> dict:
    import lightgbm as lgb

    feats = feature_columns(train)
    cats = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
    X = _prep_lgbm(train[feats], cats)
    out = {}
    for target in ("mfe_atr", "mae_atr"):
        for q in cfg["ml"]["excursions"]["quantiles"]:
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=300, learning_rate=0.05,
                                  num_leaves=15, min_child_samples=50, random_state=seed, verbose=-1)
            out[f"{target}_q{int(round(100 * q))}"] = (m.fit(X, train[target].to_numpy()), feats, cats)
    return out


# ---------------------------------------------------------------- walk-forward
def walk_forward(ds: pd.DataFrame, sessions: list[date], cfg: Config) -> dict:
    seed = int(cfg["meta"]["random_seed"])
    folds = make_folds(sessions, cfg)
    start = pd.Timestamp(cfg["ml"]["walk_forward"]["first_train_start"])
    preds, fold_info, last = [], [], {}
    for f in folds:
        train = ds[(ds["date"] >= start) & (ds["date"] <= f.train_end)]
        test = ds[(ds["date"] >= f.test_start) & (ds["date"] <= f.test_end)]
        if len(train) < int(cfg["ml"]["validation"]["min_train_samples"]) or test.empty:
            continue
        log.info("fold %d: train %d (to %s), test %d", f.year, len(train), f.train_end.date(), len(test))
        gbm = fit_model("lgbm", train, sessions, cfg, seed)
        lr = fit_model("logit", train, sessions, cfg, seed)
        qs = fit_quantiles(train, cfg, seed)
        p = test[["date", "symbol", "setup", "label", "r_net", "ret_net", "mfe_atr", "mae_atr"]].copy()
        p["fold"] = f.year
        p["p_lgbm"] = gbm.predict(test)
        p["p_logit"] = lr.predict(test)
        for k, (m, feats, cats) in qs.items():
            p[k] = m.predict(_prep_lgbm(test[feats], cats))
        preds.append(p)
        fold_info.append({"year": f.year, "train_rows": int(len(train)), "train_end": str(f.train_end.date()),
                          "test_rows": int(len(test)), "lgbm_params": gbm.params, "lgbm_calibration": gbm.calibration,
                          "logit_params": lr.params})
        last = {"model": gbm, "test": test}
    return {"predictions": pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(),
            "folds": fold_info, "last": last}
