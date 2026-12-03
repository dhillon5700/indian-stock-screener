"""Score live signals with the champion model (only when one exists).

Probabilities are always returned with the model version and its training cutoff; the
top SHAP drivers explain each prediction.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from swing.common.config import Config


def score_signals(store, cfg: Config, signals: pd.DataFrame, top_drivers: int = 5) -> Optional[dict]:
    """``signals`` in scanner format (one row per signal). Returns None without a champion."""
    from swing.backtest.data import build_backtest_data
    from swing.models.features import build_features, feature_inputs
    from swing.models.registry import load_model
    from swing.models.selection import expected_value
    from swing.models.walkforward import _prep_lgbm

    champ = load_model(store)
    if champ is None or signals is None or signals.empty:
        return None
    bundle, meta = champ
    model = bundle["classifier"]
    data = build_backtest_data(store, cfg)
    X = build_features(signals.reset_index(drop=True), feature_inputs(data, store, cfg), cfg)
    p = model.predict(X)
    ev = expected_value(pd.Series(p), signals["atr"].reset_index(drop=True), signals["close"].reset_index(drop=True),
                        signals["avg_turnover_cr"].reset_index(drop=True), cfg)
    drivers = [[] for _ in range(len(X))]
    if model.kind == "lgbm":
        try:
            import shap

            sv = shap.TreeExplainer(model.model).shap_values(_prep_lgbm(X[model.features], model.cats))
            sv = sv[1] if isinstance(sv, list) else sv
            for i in range(len(X)):
                idx = np.argsort(-np.abs(sv[i]))[:top_drivers]
                drivers[i] = [{"feature": model.features[j], "shap": float(sv[i][j]),
                               "value": X[model.features[j]].iloc[i] if not isinstance(X[model.features[j]].iloc[i], float)
                               else float(X[model.features[j]].iloc[i])} for j in idx]
        except Exception:                                   # explanations are optional; scores are not
            pass
    return {"p": p, "ev_pct": ev.to_numpy(), "drivers": drivers, "model_version": meta["version"],
            "trained_through": meta.get("trained_through")}
