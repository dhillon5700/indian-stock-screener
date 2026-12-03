"""Phase 5 machinery: folds with purge/embargo, label windows, calibration table, registry."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swing.models.train import calibration_table
from swing.models.walkforward import make_dataset, make_folds
from swing.tests.fakes import business_days, make_cfg

SESSIONS = [d.date() for d in business_days("2020-01-01", "2026-09-30")]


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def test_folds_are_yearly_purged_and_stop_before_holdout(cfg):
    folds = make_folds(SESSIONS, cfg)
    assert [f.year for f in folds] == [2022, 2023, 2024, 2025, 2026]
    sess = pd.DatetimeIndex(pd.to_datetime(SESSIONS))
    for f in folds:
        gap = sess.searchsorted(f.test_start) - sess.searchsorted(f.train_end)
        assert gap >= 40                                                   # horizon 20 + embargo 20 sessions
    assert folds[-1].test_end < pd.Timestamp("2026-04-01")                 # holdout untouched


def test_labels_needing_future_data_are_dropped(cfg):
    days = pd.to_datetime(SESSIONS[-40:])
    sig = pd.DataFrame({"date": days, "symbol": "A", "setup": "breakout"})
    feats = pd.DataFrame({"setup": "breakout", "x": np.arange(len(days), dtype=float)})
    study = sig.assign(label=0, r_net=0.0, ret_net=0.0, mfe_atr=1.0, mae_atr=1.0, exit_reason="stop", sessions=5)
    ds = make_dataset(study, feats, sig, SESSIONS, cfg)
    assert ds["date"].max() <= pd.Timestamp(SESSIONS[-22])
    assert len(ds) == 40 - 21


def test_calibration_table():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    p = np.array([0.12, 0.13, 0.14, 0.31, 0.33, 0.32, 0.34, 0.11])
    t = {b["bucket"]: b for b in calibration_table(y, p)}
    assert t["0.10-0.15"]["n"] == 4 and t["0.10-0.15"]["actual"] == pytest.approx(0.25)
    assert t["0.30-0.35"]["n"] == 4 and t["0.30-0.35"]["actual"] == pytest.approx(0.5)


def test_registry_roundtrip_and_champion(tmp_path, cfg):
    from swing.data.store import Store
    from swing.models.registry import list_models, load_model, save_model, set_status

    store = Store(cfg)
    v1 = save_model(store, cfg, {"classifier": "m1"}, {"oos_auc_pooled": 0.5})
    v2 = save_model(store, cfg, {"classifier": "m2"}, {"oos_auc_pooled": 0.55})
    assert [m["version"] for m in list_models(store)][0] in (v1, v2) and len(list_models(store)) == 2
    assert load_model(store) is None                                       # no champion yet
    set_status(store, v2, "champion")
    bundle, meta = load_model(store)
    assert bundle["classifier"] == "m2" and meta["version"] == v2


def test_train_refuses_to_reuse_the_holdout(cfg):
    from swing import services
    from swing.data.store import Store

    store = Store(cfg)
    store.set_meta("ml_holdout_evaluated", "2026-09-30T10:00:00")
    with pytest.raises(services.NotReadyError):
        services.train(services.Context(cfg, store, None, None, None))
