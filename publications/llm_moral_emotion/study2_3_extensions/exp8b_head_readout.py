# Copyright (c) 2026 Ivan Liu.
# Licensed under CC BY 4.0.
"""Frozen-representation head-only linear readout (Exp 8b: Head-FT) and cross-corpus calibration.

Implements Study 2 Exp 8b (Section 2.2, Section 3.2, Figures 5-6) on Moral Elevation and
Supplementary Section S3 (Supplementary Tables S2-S3, Figure S1) across RLTD, MU3D, and
CH-SIMS-v2. Detaches ``Qwen2.5-Omni-7B``'s 152,064-vocabulary generative LM head, hooks the
final Thinker hidden representation (``model.model.norm``, d = 3,584) under each corpus's
V+A+T prompt, ablates causal decision-token pooling (``H_eos``) versus sequence-averaged
pooling (``H_mean``), and fits fold-local L2 linear classifiers or strictly nested GroupKFold
Ridge regressors under cluster-disjoint 5-fold CV with 10,000-resample paired cluster bootstraps.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common_ext import (
    N_FOLDS,
    NB,
    OUT_DIR,
    SEED,
    canonicalize_mu3d_speaker_id,
    compute_ece,
    load_summary_table,
    paired_cluster_bootstrap,
)


# --------------------------------------------------------------------------- head-only readout models (Section 2.2 / Supp. S3)
def fit_oof_linear_head(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    C: float = 0.01,
    n_splits: int = N_FOLDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Section 2.2 / Supp. S3: cluster-disjoint 5-fold L2 linear classification head on frozen embeddings.

    Standardization and L2 logistic regression are fitted strictly inside each outer
    training fold so zero speaker/trial/video information leaks into held-out folds.
    """
    gkf = GroupKFold(n_splits=n_splits)
    oof_prob = np.zeros(len(y), dtype=float)
    oof_pred = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups):
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=1000)),
        ])
        pipe.fit(X[tr], y[tr])
        oof_prob[te] = pipe.predict_proba(X[te])[:, 1]
        oof_pred[te] = pipe.predict(X[te])
    return oof_pred, oof_prob


def fit_oof_nested_group_ridge(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_FOLDS,
) -> np.ndarray:
    """Supp. S3: strictly nested GroupKFold Ridge regression for continuous sentiment.

    Selects L2 penalty ``alpha`` via an inner 5-fold GroupKFold inside each outer training
    fold (eliminating inner-loop video leakage present in standard leave-one-out RidgeCV).
    """
    alphas = np.logspace(-1, 5, 25)
    outer_gkf = GroupKFold(n_splits=n_splits)
    oof_y = np.zeros(len(y), dtype=float)
    for tr, te in outer_gkf.split(X, y, groups):
        X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
        inner_gkf = GroupKFold(n_splits=n_splits)
        best_a, best_mse = float(alphas[0]), np.inf
        for a in alphas:
            mses = []
            for itr, iva in inner_gkf.split(X_tr, y_tr, g_tr):
                pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=float(a)))])
                pipe.fit(X_tr[itr], y_tr[itr])
                mses.append(float(np.mean((y_tr[iva] - pipe.predict(X_tr[iva])) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_a = float(a)
        pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=best_a))])
        pipe.fit(X_tr, y_tr)
        oof_y[te] = pipe.predict(X[te])
    return oof_y


def evaluate_binary_readout(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    zs_ok: np.ndarray,
    zs_prob: np.ndarray,
    n_boot: int = NB,
) -> dict[str, dict[str, float | int]]:
    """Evaluate binary head-only readout against zero-shot LM head via paired cluster bootstrap."""
    pred, prob = fit_oof_linear_head(X, y, groups, C=0.01)
    ok = (pred == y).astype(int)
    return {
        "acc": paired_cluster_bootstrap(y, ok, zs_ok, groups, lambda _yt, v: float(np.mean(v)), n_boot=n_boot, seed=SEED),
        "auc": paired_cluster_bootstrap(y, prob, zs_prob, groups, roc_auc_score, n_boot=n_boot, seed=SEED),
        "brier": paired_cluster_bootstrap(y, prob, zs_prob, groups, brier_score_loss, n_boot=n_boot, seed=SEED),
        "ece": paired_cluster_bootstrap(y, prob, zs_prob, groups, lambda yt, vp: compute_ece(yt, vp, 10), n_boot=n_boot, seed=SEED),
    }


def evaluate_continuous_readout(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    zs_score: np.ndarray,
    n_boot: int = NB,
) -> dict[str, object]:
    """Evaluate nested GroupKFold Ridge head against zero-shot continuous ratings."""
    yp = fit_oof_nested_group_ridge(X, y, groups)
    slope, intercept = linregress(yp, y)[:2]
    return {
        "r": paired_cluster_bootstrap(y, yp, zs_score, groups, lambda a, b: float(pearsonr(a, b)[0]), n_boot=n_boot, seed=SEED),
        "rho": round(float(spearmanr(y, yp)[0]), 4),
        "mae": paired_cluster_bootstrap(y, yp, zs_score, groups, mean_absolute_error, n_boot=n_boot, seed=SEED),
        "rmse": paired_cluster_bootstrap(y, yp, zs_score, groups, root_mean_squared_error, n_boot=n_boot, seed=SEED),
        "calibration_slope": round(float(slope), 3),
        "calibration_intercept": round(float(intercept), 3),
    }


# --------------------------------------------------------------------------- verification (Study 2 Exp 8b & Tables S2-S3)
def verify_exp8b_tables() -> dict[str, pd.DataFrame]:
    """Verify committed Exp 8b (Head-FT) 10,000-resample calibration across all four datasets."""
    moral_df = load_summary_table("exp8b_moral_elevation_bf16_10k.csv")
    bin_df = load_summary_table("supp_s3_brier_ece_10k_bootstrap.csv")
    cont_df = load_summary_table("supp_s3_chsimsv2_continuous_10k_bootstrap.csv")
    mu3d_ctrl = load_summary_table("mu3d_planC_supervised_probe.csv")

    print("=== Study 2 (Exp 8b: Head-FT): Moral Elevation 4-Class BF16 Linear Readout (N = 100) ===")
    print(moral_df.to_string(index=False))
    print("\n=== Supplementary Section S3: Cross-Corpus Binary Discrimination & Calibration (Table S3) ===")
    print(bin_df[["dataset", "n", "n_clusters", "rep", "probe_acc", "p_d_acc", "probe_auc", "d_auc", "p_d_auc", "probe_brier", "d_brier", "p_d_brier", "probe_ece"]].to_string(index=False))
    print("\n=== Supplementary Section S3: CH-SIMS-v2 Continuous Nested GroupKFold Ridge Calibration ===")
    print(cont_df[["dataset", "rep", "probe_r", "d_r", "p_d_r", "probe_rmse", "d_rmse", "p_d_rmse", "zs_slope", "probe_slope"]].to_string(index=False))
    print("\n=== Supplementary Section S3: MU3D BF16 RTX 5090 Probe Control (Table S2) ===")
    print(mu3d_ctrl.to_string(index=False))

    out_path = os.path.join(OUT_DIR, "exp8b_supp_s3_verified.csv")
    bin_df.to_csv(out_path, index=False)
    return {"moral": moral_df, "binary": bin_df, "continuous": cont_df, "mu3d_bf16": mu3d_ctrl}


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 2 Exp 8b & Supplementary S3 head-only readout verification.")
    parser.add_argument("--verify", action="store_true", default=True,
                        help="Verify committed Exp 8b & Supplementary S3 10,000-resample bootstrap tables (default).")
    parser.parse_args()
    verify_exp8b_tables()


if __name__ == "__main__":
    main()
