"""Benchmark evaluation metric S and per-subclass breakdown."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score


def compute_benchmark_score(
    y_true: np.ndarray,
    scores: np.ndarray,
    p_true: np.ndarray,
    p_pred: np.ndarray,
    m2_true: np.ndarray,
    m2_pred: np.ndarray,
    subclasses: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute primary metric S and subclass breakdowns.

    S = 0.50*PR_AUC + 0.35*F0.5 + 0.15*Recovery(dP/P<0.15 & dM2/M2<0.25) - 0.50*FPR_impostor
    """
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    p_t = np.asarray(p_true, dtype=np.float64)
    p_p = np.asarray(p_pred, dtype=np.float64)
    m_t = np.asarray(m2_true, dtype=np.float64)
    m_p = np.asarray(m2_pred, dtype=np.float64)

    if not np.all(np.isfinite(s)) or np.any(s < -1e-6) or np.any(s > 1.0 + 1e-6):
        raise ValueError("Scores must be finite and within [0, 1].")
    if float(np.std(s)) < 1e-5:
        # Allow explicit trivial check reporting without crashing callers if desired, or compute exact trivial
        pass

    pr_auc = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5

    y_hat = (s >= threshold).astype(np.int32)
    prec = float(precision_score(y, y_hat, zero_division=0))
    rec = float(recall_score(y, y_hat, zero_division=0))
    beta2 = 0.25  # F_0.5
    f05 = (1.0 + beta2) * prec * rec / (beta2 * prec + rec) if (prec + rec) > 0 else 0.0

    pos_mask = y == 1
    if np.any(pos_mask):
        valid_pm = pos_mask & np.isfinite(p_t) & (p_t > 0) & np.isfinite(m_t) & (m_t > 0)
        if np.any(valid_pm):
            ok_p = np.abs(p_p[valid_pm] - p_t[valid_pm]) / p_t[valid_pm] < 0.15
            ok_m = np.abs(m_p[valid_pm] - m_t[valid_pm]) / m_t[valid_pm] < 0.25
            recovery = float(np.mean(ok_p & ok_m & (y_hat[valid_pm] == 1)))
        else:
            recovery = 0.0
    else:
        recovery = 0.0

    neg_mask = y == 0
    fpr = float(np.mean(y_hat[neg_mask] == 1)) if np.any(neg_mask) else 0.0

    score = 0.50 * pr_auc + 0.35 * f05 + 0.15 * recovery - 0.50 * fpr

    out: Dict[str, Any] = {
        "S": float(score),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": prec,
        "recall": rec,
        "f05": float(f05),
        "recovery": recovery,
        "fpr_impostor": fpr,
        "n_total": int(len(y)),
        "n_pos": int(np.sum(pos_mask)),
        "n_neg": int(np.sum(neg_mask)),
    }

    if subclasses is not None:
        sub_arr = np.asarray(subclasses)
        sub_dict = {}
        for cls_name in np.unique(sub_arr):
            m = sub_arr == cls_name
            n_c = int(np.sum(m))
            if n_c == 0:
                continue
            y_c = y[m]
            yh_c = y_hat[m]
            s_c = s[m]
            if np.all(y_c == 1):
                tpr_c = float(np.mean(yh_c == 1))
                vp = np.isfinite(p_t[m]) & (p_t[m] > 0) & np.isfinite(m_t[m]) & (m_t[m] > 0)
                rec_c = float(
                    np.mean(
                        (np.abs(p_p[m][vp] - p_t[m][vp]) / p_t[m][vp] < 0.15)
                        & (np.abs(m_p[m][vp] - m_t[m][vp]) / m_t[m][vp] < 0.25)
                        & (yh_c[vp] == 1)
                    )
                ) if np.any(vp) else 0.0
                sub_dict[str(cls_name)] = {
                    "n": n_c,
                    "tpr_at_0.5": tpr_c,
                    "param_recovery": rec_c,
                    "median_score": float(np.median(s_c)),
                }
            else:
                fpr_c = float(np.mean(yh_c == 1))
                sub_dict[str(cls_name)] = {
                    "n": n_c,
                    "fpr_at_0.5": fpr_c,
                    "median_score": float(np.median(s_c)),
                }
        out["subclasses"] = sub_dict

    return out
