"""Batch scoring with a registered model: raw transactions -> cleaned -> feature table -> calibrated risk."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import clean_transactions
from .config import Config, SnapshotConfig
from .contracts import validate_feature_frame, validate_raw_transactions
from .features import FeatureEncoder, build_dataset, data_end_exclusive
from .registry import load_artifact, read_manifest


def score_with_registry(raw: pd.DataFrame, run_dir: str | Path, cfg: Config,
                        asof: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Score every active customer at `asof` (default: data end) with the run's champion + calibrator."""
    mdir = Path(run_dir) / "models"
    man = read_manifest(mdir)
    enc = FeatureEncoder.from_dict(man["encoder"], cfg.features)
    model = load_artifact(mdir, man["champion"])
    cal = load_artifact(mdir, man["calibrator"])
    validate_raw_transactions(raw)
    purchases, returns, _ = clean_transactions(raw, cfg.cleaning, cfg.privacy, cfg.data)
    when = pd.Timestamp(asof) if asof is not None else data_end_exclusive(purchases)
    snap = SnapshotConfig(**man["snapshot_config"])
    cohort = build_dataset(purchases, returns, [when], snap, with_labels=False)
    X = enc.transform(cohort)
    if list(X.columns) != list(man["features"]):
        raise ValueError("feature columns differ from the registered model")
    validate_feature_frame(X, cfg.features.forbidden_features)
    p = cal.transform(model.predict_proba(X.to_numpy()))
    out = pd.DataFrame({"customer_key": cohort["customer_key"].astype("string"), "p_churn": p,
                        "asof": str(when.date())})
    info = {"run_id": man["run_id"], "champion": man["champion"], "n_scored": int(len(out)),
            "unknown_category_rate": enc.unknown_rate(cohort),
            "mean_p_churn": float(np.mean(p)) if len(p) else None}
    return out, info
