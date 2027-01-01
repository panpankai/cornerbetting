from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom

from ht_ft import DEFAULT_EMPIRICAL_2H_SHARE
from model import PolyUNegBinCornerModel, calculate_ev, calculate_staking, grade_bet_outcome


# ============================================================
# 1. Core Statistical Helpers (Zero External Dependencies)
# ============================================================

def _roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # Handle ties via average rank
    sp = p[order]
    i = 0
    n = len(sp)
    while i < n:
        j = i + 1
        while j < n and sp[j] == sp[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return np.nan
    y, p = y[mask], p[mask]
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return np.nan
    return float(np.mean((p[mask] - y[mask]) ** 2))


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return np.nan
    x, y = x[mask], y[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _fit_nb_kappa_mle(y: np.ndarray, mu: np.ndarray, low: float = 4.0, high: float = 80.0) -> float:
    """2-stage residual MLE for Negative Binomial dispersion kappa given fixed mean vector mu."""
    y_arr = np.asarray(y, dtype=float)
    mu_arr = np.clip(np.asarray(mu, dtype=float), 0.1, 30.0)
    mask = np.isfinite(y_arr) & np.isfinite(mu_arr) & (y_arr >= 0)
    y_arr, mu_arr = y_arr[mask], mu_arr[mask]
    if len(y_arr) < 20:
        return float(np.clip(25.0, low, high))

    def nll(log_k_arr):
        k = float(np.exp(np.clip(log_k_arr[0], np.log(low), np.log(high))))
        ll = (
            gammaln(y_arr + k)
            - gammaln(k)
            - gammaln(y_arr + 1.0)
            + k * np.log(k / (k + mu_arr))
            + y_arr * np.log(mu_arr / (k + mu_arr))
        )
        return float(-np.sum(ll))

    res = minimize(nll, x0=np.array([np.log(25.0)]), bounds=[(np.log(low), np.log(high))], method="L-BFGS-B")
    k_hat = float(np.exp(res.x[0])) if res.success else 25.0
    return float(np.clip(k_hat, low, high))


# ============================================================
# 2. Data Preparation (Strictly Anchored Verified HT/FT Rows)
# ============================================================

def prepare_ht_training_frame(df_ht: pd.DataFrame) -> pd.DataFrame:
    """
    Filter `match_ht_ft_stats` to split-verified matches with causal Part 1 pre-match team anchors
    (`pre_match_mu_home`, `pre_match_mu_away`) and deterministic chronological ordering.
    """
    if df_ht is None or df_ht.empty:
        return pd.DataFrame()
    req = {
        "match_date_utc", "league", "home_team", "away_team",
        "ht_home_goals", "ht_away_goals",
        "ht_home_corners", "ht_away_corners",
        "ft_home_corners", "ft_away_corners",
    }
    if not req.issubset(df_ht.columns):
        return pd.DataFrame()

    sub = df_ht.copy()
    if "split_verified" in sub.columns:
        sub = sub[sub["split_verified"].fillna(False).astype(bool)].copy()
    if sub.empty:
        return pd.DataFrame()

    num_cols = [
        "ht_home_goals", "ht_away_goals",
        "ht_home_corners", "ht_away_corners",
        "ft_home_corners", "ft_away_corners",
        "sh_home_corners", "sh_away_corners",
        "ht_home_red", "ht_away_red",
        "first_red_card_minute",
        "pre_match_mu", "pre_match_mu_home", "pre_match_mu_away",
        "pre_match_sup", "pre_match_kappa", "pre_match_kappa_team",
    ]
    for col in num_cols:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
        else:
            sub[col] = np.nan

    if "first_red_card_team" not in sub.columns:
        sub["first_red_card_team"] = None

    # Derive 2H home/away corners cleanly if sh_* missing
    sub["sh_home_corners"] = sub["sh_home_corners"].fillna(sub["ft_home_corners"] - sub["ht_home_corners"])
    sub["sh_away_corners"] = sub["sh_away_corners"].fillna(sub["ft_away_corners"] - sub["ht_away_corners"])

    # Require valid HT/FT counts and non-negative 2H splits
    valid_core = (
        sub["ht_home_goals"].notna()
        & sub["ht_away_goals"].notna()
        & sub["ht_home_corners"].notna()
        & sub["ht_away_corners"].notna()
        & sub["ft_home_corners"].notna()
        & sub["ft_away_corners"].notna()
        & (sub["sh_home_corners"] >= 0)
        & (sub["sh_away_corners"] >= 0)
    )
    sub = sub[valid_core].copy()
    if sub.empty:
        return pd.DataFrame()

    # Require causal Part 1 team anchors (pre_match_mu_home & pre_match_mu_away)
    has_anchors = (
        sub["pre_match_mu_home"].notna()
        & sub["pre_match_mu_away"].notna()
        & (sub["pre_match_mu_home"] > 0.2)
        & (sub["pre_match_mu_away"] > 0.2)
    )
    sub = sub[has_anchors].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["pre_match_mu"] = sub["pre_match_mu"].fillna(sub["pre_match_mu_home"] + sub["pre_match_mu_away"])
    sub["ht_total_corners"] = sub["ht_home_corners"] + sub["ht_away_corners"]
    sub["sh_total_corners"] = sub["sh_home_corners"] + sub["sh_away_corners"]
    sub["ft_total_corners"] = sub["ft_home_corners"] + sub["ft_away_corners"]

    # Airtight 1H red card counts: combine ht_*_red with first_red_card_minute <= 45 fallback
    hr = sub["ht_home_red"].fillna(0.0).clip(lower=0.0)
    ar = sub["ht_away_red"].fillna(0.0).clip(lower=0.0)
    fr_min = sub["first_red_card_minute"]
    fr_tm = sub["first_red_card_team"].astype(str).str.upper()
    early_h_red = (fr_min.notna() & (fr_min <= 45) & (fr_tm == "H")).astype(float)
    early_a_red = (fr_min.notna() & (fr_min <= 45) & (fr_tm == "A")).astype(float)
    sub["red_1h_h"] = np.maximum(hr, early_h_red)
    sub["red_1h_a"] = np.maximum(ar, early_a_red)

    sub["match_date_utc"] = sub["match_date_utc"].astype(str).str.slice(0, 10)
    sub = sub.sort_values(
        ["match_date_utc", "league", "home_team", "away_team"],
        kind="mergesort",
    ).reset_index(drop=True)
    return sub


# ============================================================
# 3. Phase 2 Team-Level 2H Negative Binomial Corner Model
# ============================================================

class Phase2HTCornerModel:
    """
    Compact 5-parameter stacked team-level 2H Negative Binomial corner model:
        log(lambda_team_2H) = log(s_2H * mu_team_pre)
                              + b0
                              + b_trail * log1p(clip(-HT_GD_team, 0, 2))
                              + b_lead  * clip(HT_GD_team, 0, 2)
                              + b_red   * clip(opp_1h_red - own_1h_red, -1, 1)
                              + b_1h    * clip(log((c1_team + 0.5) / ((1 - s_2H) * mu_team_pre + 0.5)), -1.2, 1.2)

    Then sums lambda_2H_total = lambda_2H_H + lambda_2H_A and fits 2-stage residual MLE
    for conditional 2H match-total dispersion kappa_2h_total (capturing negative HC/AC correlation)
    plus kappa_2h_team for team-level 2H corners.
    """

    FEATURES = [
        "gd_trail_log",
        "gd_lead",
        "red_1h_net",
        "resid_1h_team",
    ]
    FEATURE_LABELS = {
        "intercept": "Intercept (calibration check)",
        "gd_trail_log": "Trailing HT Goals [log(1 + trail)]",
        "gd_lead": "Leading HT Goals [clip(lead, 0..2)]",
        "red_1h_net": "1H Net Red Card [opp_red - own_red]",
        "resid_1h_team": "1H Team Corner Pace Residual",
    }

    MAX_ABS_LOG_ADJ = 0.55  # Caps extreme joint collisions (e.g. Trailing 2+ + Opp Red + Hot 1H) to [0.58x, 1.73x]
    MAX_TOTAL_KAPPA_2H = 42.0  # Conservative 2H match-total dispersion cap to avoid over-tight tails on small Holdouts

    def __init__(self, l2_reg: float = 0.03):
        self.l2_reg = float(l2_reg)
        self.s_2h_: float = DEFAULT_EMPIRICAL_2H_SHARE
        self.beta_: np.ndarray = np.zeros(1 + len(self.FEATURES), dtype=float)
        self.kappa_team_: float = 10.0
        self.kappa_total_: float = 30.0
        self.train_n_matches_: int = 0

    @staticmethod
    def _build_stacked_arrays(df: pd.DataFrame, s_2h: float):
        """Convert N match rows into 2*N stacked team-half rows (Home first, then Away)."""
        s_1h = max(0.25, 1.0 - float(s_2h))
        mu_h = df["pre_match_mu_home"].to_numpy(dtype=float)
        mu_a = df["pre_match_mu_away"].to_numpy(dtype=float)
        gd_h = (df["ht_home_goals"] - df["ht_away_goals"]).to_numpy(dtype=float)
        gd_a = -gd_h
        r_h = df["red_1h_h"].to_numpy(dtype=float)
        r_a = df["red_1h_a"].to_numpy(dtype=float)
        c1_h = df["ht_home_corners"].to_numpy(dtype=float)
        c1_a = df["ht_away_corners"].to_numpy(dtype=float)
        y2_h = df["sh_home_corners"].to_numpy(dtype=float)
        y2_a = df["sh_away_corners"].to_numpy(dtype=float)

        mu_tm = np.concatenate([mu_h, mu_a])
        gd_tm = np.concatenate([gd_h, gd_a])
        red_net = np.concatenate([np.clip(r_a - r_h, -1.0, 1.0), np.clip(r_h - r_a, -1.0, 1.0)])
        c1_tm = np.concatenate([c1_h, c1_a])
        y2_tm = np.concatenate([y2_h, y2_a])

        offset = np.log(np.clip(float(s_2h) * mu_tm, 0.15, 20.0))
        gd_trail_log = np.log1p(np.clip(-gd_tm, 0.0, 2.0))
        gd_lead = np.clip(gd_tm, 0.0, 2.0)
        exp_1h = np.clip(s_1h * mu_tm, 0.15, 20.0)
        resid_1h = np.clip(np.log((c1_tm + 0.5) / (exp_1h + 0.5)), -1.2, 1.2)

        X = np.column_stack([
            np.ones(len(mu_tm), dtype=float),
            gd_trail_log,
            gd_lead,
            red_net,
            resid_1h,
        ])
        return X, offset, y2_tm

    def fit(self, df_train: pd.DataFrame) -> "Phase2HTCornerModel":
        if df_train.empty:
            return self
        tot_ft = float(df_train["ft_total_corners"].sum())
        tot_2h = float(df_train["sh_total_corners"].sum())
        if tot_ft > 0:
            self.s_2h_ = float(np.clip(tot_2h / tot_ft, 0.45, 0.65))
        else:
            self.s_2h_ = DEFAULT_EMPIRICAL_2H_SHARE
        self.train_n_matches_ = len(df_train)

        X, offset, y = self._build_stacked_arrays(df_train, self.s_2h_)

        # Stage 1: Joint Negative Binomial MLE for 5 global mean params + team kappa
        # Slightly stronger L2 penalty on red_1h_net because 1H reds occur in ~5-7% of matches
        reg_vec = np.array([0.002, self.l2_reg, self.l2_reg, self.l2_reg * 4.0, self.l2_reg * 2.0], dtype=float)

        def nll(params):
            beta = params[:-1]
            log_k = float(np.clip(params[-1], np.log(2.5), np.log(50.0)))
            k = math.exp(log_k)
            adj = np.clip(X @ beta, -self.MAX_ABS_LOG_ADJ, self.MAX_ABS_LOG_ADJ)
            eta = np.clip(offset + adj, -2.5, 3.2)
            mu = np.exp(eta)
            ll = (
                gammaln(y + k)
                - gammaln(k)
                - gammaln(y + 1.0)
                + k * np.log(k / (k + mu))
                + y * np.log(mu / (k + mu))
            )
            penalty = float(np.sum(reg_vec * (beta ** 2))) * len(y) * 0.05
            return float(-np.sum(ll)) + penalty

        init = np.zeros(X.shape[1] + 1, dtype=float)
        init[-1] = math.log(12.0)
        bounds = [
            (-0.6, 0.6),   # intercept
            (-0.1, 0.7),   # gd_trail_log
            (-0.6, 0.2),   # gd_lead
            (-0.5, 0.7),   # red_1h_net
            (-0.4, 0.4),   # resid_1h_team
            (math.log(2.5), math.log(50.0)),
        ]
        res = minimize(nll, x0=init, bounds=bounds, method="L-BFGS-B")
        if res.success or np.all(np.isfinite(res.x)):
            self.beta_ = np.asarray(res.x[:-1], dtype=float)
            self.kappa_team_ = float(np.clip(math.exp(float(res.x[-1])), 3.0, 50.0))

        # Stage 2: Residual MLE for conditional 2H match-total dispersion kappa_2h_total
        lam_h, lam_a, lam_tot = self.predict_df(df_train)
        y_tot = df_train["sh_total_corners"].to_numpy(dtype=float)
        self.kappa_total_ = _fit_nb_kappa_mle(y_tot, lam_tot, low=6.0, high=self.MAX_TOTAL_KAPPA_2H)
        # Re-polish team kappa with fixed beta
        y_tm = np.concatenate([
            df_train["sh_home_corners"].to_numpy(dtype=float),
            df_train["sh_away_corners"].to_numpy(dtype=float),
        ])
        self.kappa_team_ = _fit_nb_kappa_mle(y_tm, np.concatenate([lam_h, lam_a]), low=3.0, high=50.0)
        return self

    def predict_df(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        if n == 0:
            empty = np.array([], dtype=float)
            return empty, empty, empty
        X, offset, _ = self._build_stacked_arrays(df, self.s_2h_)
        adj = np.clip(X @ self.beta_, -self.MAX_ABS_LOG_ADJ, self.MAX_ABS_LOG_ADJ)
        eta = np.clip(offset + adj, -2.5, 3.2)
        lam = np.exp(eta)
        lam_h = lam[:n]
        lam_a = lam[n:]
        return lam_h, lam_a, lam_h + lam_a

    def predict_single_ht(
        self,
        pre_mu_home: float,
        pre_mu_away: float,
        ht_home_goals: int,
        ht_away_goals: int,
        ht_home_corners: int | None = None,
        ht_away_corners: int | None = None,
        ht_home_red: int = 0,
        ht_away_red: int = 0,
    ) -> dict:
        """Exact Half-Time 2nd-Half team & total corner prediction."""
        s_2h = float(self.s_2h_)
        s_1h = max(0.25, 1.0 - s_2h)
        gd_h = int(ht_home_goals) - int(ht_away_goals)
        rh = max(0, int(ht_home_red))
        ra = max(0, int(ht_away_red))

        out_lam = []
        for pre_mu, gd_val, own_r, opp_r, c1_val in (
            (float(pre_mu_home), gd_h, rh, ra, ht_home_corners),
            (float(pre_mu_away), -gd_h, ra, rh, ht_away_corners),
        ):
            off = math.log(max(0.15, s_2h * pre_mu))
            f_trail = math.log1p(float(np.clip(-gd_val, 0, 2)))
            f_lead = float(np.clip(gd_val, 0, 2))
            f_red = float(np.clip(opp_r - own_r, -1, 1))
            if c1_val is not None:
                exp_1h = max(0.15, s_1h * pre_mu)
                f_res = float(np.clip(math.log((max(0, int(c1_val)) + 0.5) / (exp_1h + 0.5)), -1.2, 1.2))
            else:
                f_res = 0.0
            x_vec = np.array([1.0, f_trail, f_lead, f_red, f_res], dtype=float)
            adj = float(np.clip(float(np.dot(x_vec, self.beta_)), -self.MAX_ABS_LOG_ADJ, self.MAX_ABS_LOG_ADJ))
            eta = float(np.clip(off + adj, -2.5, 3.2))
            out_lam.append(math.exp(eta))

        lam_h, lam_a = out_lam[0], out_lam[1]
        lam_tot = lam_h + lam_a
        neut_h = float(pre_mu_home) * s_2h
        neut_a = float(pre_mu_away) * s_2h
        neut_tot = neut_h + neut_a
        return {
            "lam_2h_home": lam_h,
            "lam_2h_away": lam_a,
            "lam_2h_total": lam_tot,
            "neutral_2h_total": neut_tot,
            "delta_vs_neutral": lam_tot - neut_tot,
            "kappa_2h_total": float(self.kappa_total_),
            "kappa_2h_team": float(self.kappa_team_),
            "vmr_2h": 1.0 + lam_tot / max(float(self.kappa_total_), 1.0),
            "s_2h": s_2h,
        }


# ============================================================
# 4. Chronological Validation Bundle (Train 70% vs Holdout 30%)
# ============================================================

def _nb_over_prob_vec(lam: np.ndarray, kap: float, line: float) -> np.ndarray:
    lam_arr = np.clip(np.asarray(lam, dtype=float), 0.05, 40.0)
    k = max(float(kap), 1.0)
    p_scipy = k / (lam_arr + k)
    c_floor = int(math.floor(float(line)))
    p_under = nbinom.cdf(c_floor, k, p_scipy)
    return np.clip(1.0 - p_under, 1e-6, 1.0 - 1e-6)


def _nb_ft_over_prob_vec(c1: np.ndarray, lam_2h: np.ndarray, kap_2h: float, ft_line: float) -> np.ndarray:
    """P(C_1H + C_2H > ft_line) for each match given actual 1H corners c1 and 2H NB parameters."""
    c1_arr = np.asarray(c1, dtype=float)
    lam_arr = np.clip(np.asarray(lam_2h, dtype=float), 0.05, 40.0)
    k = max(float(kap_2h), 1.0)
    p_scipy = k / (lam_arr + k)
    needed_floor = np.floor(float(ft_line) - c1_arr).astype(int)
    p_over = np.ones(len(c1_arr), dtype=float)
    pos = needed_floor >= 0
    if np.any(pos):
        p_over[pos] = 1.0 - nbinom.cdf(needed_floor[pos], k, p_scipy[pos])
    return np.clip(p_over, 1e-6, 1.0 - 1e-6)


def _summarize_ht_split(label: str, df_sub: pd.DataFrame, is_neutral: bool = False) -> dict:
    if df_sub.empty:
        return {"Split": label, "Matches": 0}
    y2 = df_sub["sh_total_corners"].to_numpy(dtype=float)
    pred_col = "neutral_2h_total" if is_neutral else "pred_2h_total"
    p45_col = "neutral_p_2h_o45" if is_neutral else "pred_p_2h_o45"
    ft95_col = "neutral_p_ft_o95" if is_neutral else "pred_p_ft_o95"

    yhat = df_sub[pred_col].to_numpy(dtype=float)
    p45 = df_sub[p45_col].to_numpy(dtype=float)
    p_ft95 = df_sub[ft95_col].to_numpy(dtype=float)
    y_o45 = (y2 > 4.5).astype(float)
    y_ft95 = (df_sub["ft_total_corners"].to_numpy(dtype=float) > 9.5).astype(float)

    return {
        "Split": label,
        "Matches": len(df_sub),
        "Date Range": f"{df_sub['match_date_utc'].min()} → {df_sub['match_date_utc'].max()}",
        "Actual 2H": round(float(np.mean(y2)), 2),
        "Pred 2H": round(float(np.mean(yhat)), 2),
        "Mean Bias": round(float(np.mean(yhat - y2)), 3),
        "2H MAE": round(float(np.mean(np.abs(y2 - yhat))), 3),
        "2H RMSE": round(float(np.sqrt(np.mean((y2 - yhat) ** 2))), 3),
        "2H Corr (r)": round(_pearson_r(y2, yhat), 3),
        "2H O4.5 Brier": round(_brier(y_o45, p45), 4),
        "2H O4.5 LL": round(_log_loss(y_o45, p45), 4),
        "2H O4.5 AUC": round(_roc_auc(y_o45, p45), 4),
        "FT O9.5 LL": round(_log_loss(y_ft95, p_ft95), 4),
        "FT O9.5 AUC": round(_roc_auc(y_ft95, p_ft95), 4),
    }


def _build_ht_league_table(df_sub: pd.DataFrame) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame()
    rows = []
    for lg, grp in df_sub.groupby("league", sort=True):
        y2 = grp["sh_total_corners"].to_numpy(dtype=float)
        yhat = grp["pred_2h_total"].to_numpy(dtype=float)
        yneut = grp["neutral_2h_total"].to_numpy(dtype=float)
        y_o45 = (y2 > 4.5).astype(float)
        p45 = grp["pred_p_2h_o45"].to_numpy(dtype=float)
        n45 = grp["neutral_p_2h_o45"].to_numpy(dtype=float)
        y_ft95 = (grp["ft_total_corners"].to_numpy(dtype=float) > 9.5).astype(float)
        p_ft95 = grp["pred_p_ft_o95"].to_numpy(dtype=float)
        n_ft95 = grp["neutral_p_ft_o95"].to_numpy(dtype=float)

        ll_mod = _log_loss(y_o45, p45)
        ll_neu = _log_loss(y_o45, n45)
        rows.append({
            "League": lg,
            "Matches": len(grp),
            "Actual 2H": round(float(np.mean(y2)), 2),
            "Pred 2H": round(float(np.mean(yhat)), 2),
            "Bias": round(float(np.mean(yhat - y2)), 3),
            "2H MAE": round(float(np.mean(np.abs(y2 - yhat))), 3),
            "Neut MAE": round(float(np.mean(np.abs(y2 - yneut))), 3),
            "2H O4.5 LL": round(ll_mod, 4),
            "ΔLL vs Neut": round(ll_mod - ll_neu, 4),
            "2H Corr (r)": round(_pearson_r(y2, yhat), 3),
            "2H O4.5 AUC": round(_roc_auc(y_o45, p45), 4),
            "FT O9.5 LL": round(_log_loss(y_ft95, p_ft95), 4),
            "FT ΔLL vs Neut": round(_log_loss(y_ft95, p_ft95) - _log_loss(y_ft95, n_ft95), 4),
        })
    return pd.DataFrame(rows).sort_values("2H O4.5 LL", ascending=True).reset_index(drop=True)


def _build_ht_calibration_table(df_sub: pd.DataFrame) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame()
    bins = [
        ("< 40%", 0.0, 0.40),
        ("40% – 50%", 0.40, 0.50),
        ("50% – 60%", 0.50, 0.60),
        ("60% – 70%", 0.60, 0.70),
        ("70%+", 0.70, 1.01),
    ]
    p = df_sub["pred_p_2h_o45"].to_numpy(dtype=float)
    y = (df_sub["sh_total_corners"].to_numpy(dtype=float) > 4.5).astype(float)
    rows = []
    for lbl, lo, hi in bins:
        m = (p >= lo) & (p < hi)
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        avg_p = float(np.mean(p[m])) * 100.0
        act_p = float(np.mean(y[m])) * 100.0
        rows.append({
            "Pred 2H O4.5 Bin": lbl,
            "Matches": cnt,
            "Avg Pred %": round(avg_p, 1),
            "Actual Hit %": round(act_p, 1),
            "Gap (Actual - Pred)": round(act_p - avg_p, 1),
        })
    return pd.DataFrame(rows)


def build_ht_corner_level_tables(eval_df: pd.DataFrame, vig_margin: float = 0.07) -> dict[str, pd.DataFrame]:
    """
    2H corner-level Big/Small win rates & synthetic vig-adjusted Sim ROI% across lines (3.5, 4.5, 5.5, 6.5)
    for Train (70%), Holdout (30% Unseen), and Combined (100%) — mirrors Tab 4 Table 4.
    """
    def _one_slice(df_s: pd.DataFrame) -> pd.DataFrame:
        if df_s.empty:
            return pd.DataFrame()
        rows = []
        vig_mult = 1.0 + float(vig_margin)
        y2 = df_s["sh_total_corners"].to_numpy(dtype=float)
        lam2 = df_s["pred_2h_total"].to_numpy(dtype=float)
        kap2 = float(df_s["pred_kappa_2h"].iloc[0]) if "pred_kappa_2h" in df_s.columns else 30.0
        n_tot = len(df_s)

        def _fmt_cell(hits: int, n: int, raw_rate: float) -> str:
            if n == 0:
                return "0/0 (—)"
            wr = hits / n
            if raw_rate <= 1e-6:
                return f"{hits}/{n} ({wr*100:.1f}%)"
            synth_odds = 1.0 / (raw_rate * vig_mult)
            sim_roi = (wr * synth_odds - 1.0) * 100.0
            return f"{hits}/{n} ({wr*100:.1f}% | {sim_roi:+.1f}%)"

        for ln in (3.5, 4.5, 5.5, 6.5):
            p_over = _nb_over_prob_vec(lam2, kap2, ln)
            p_under = 1.0 - p_over
            is_big = y2 > ln
            is_sml = ~is_big
            raw_b = float(np.mean(is_big))
            raw_s = float(np.mean(is_sml))
            be_b = (1.0 / raw_b) if raw_b > 1e-6 else np.nan
            be_s = (1.0 / raw_s) if raw_s > 1e-6 else np.nan

            m_b50 = p_over >= 0.50
            m_s50 = p_over < 0.50
            m_b58 = p_over >= 0.58
            m_s58 = p_under >= 0.58

            rows.append({
                "2H Line": ln,
                "Big Raw (b)": f"{int(is_big.sum())}/{n_tot} ({raw_b*100:.1f}% | BE {be_b:.2f})" if pd.notna(be_b) else "—",
                "Small Raw (s)": f"{int(is_sml.sum())}/{n_tot} ({raw_s*100:.1f}% | BE {be_s:.2f})" if pd.notna(be_s) else "—",
                "Model Big (P≥50%)": _fmt_cell(int(is_big[m_b50].sum()), int(m_b50.sum()), raw_b),
                "Model Small (P<50%)": _fmt_cell(int(is_sml[m_s50].sum()), int(m_s50.sum()), raw_s),
                "High-Conv Big (P≥58%)": _fmt_cell(int(is_big[m_b58].sum()), int(m_b58.sum()), raw_b),
                "High-Conv Small (P≥58%)": _fmt_cell(int(is_sml[m_s58].sum()), int(m_s58.sum()), raw_s),
            })
        return pd.DataFrame(rows)

    if eval_df is None or eval_df.empty:
        return {"train": pd.DataFrame(), "holdout": pd.DataFrame(), "combined": pd.DataFrame()}
    return {
        "train": _one_slice(eval_df[eval_df["split"] == "train"]),
        "holdout": _one_slice(eval_df[eval_df["split"] == "holdout"]),
        "combined": _one_slice(eval_df),
    }


def _train_phase2_ht_bundle_impl(df_ht: pd.DataFrame) -> dict:
    clean_df = prepare_ht_training_frame(df_ht)
    n_total = len(clean_df)
    if n_total < 80:
        return {
            "ready": False,
            "reason": f"Need at least 80 anchored verified HT/FT matches to train Phase 2 (currently {n_total}).",
            "anchored_n": n_total,
            "stat_gate_passed": False,
            "prod_model": None,
            "val_model": None,
            "eval_predictions": pd.DataFrame(),
        }

    split_idx = int(round(n_total * 0.70))
    split_idx = max(50, min(n_total - 25, split_idx))
    df_train = clean_df.iloc[:split_idx].copy().reset_index(drop=True)
    df_holdout = clean_df.iloc[split_idx:].copy().reset_index(drop=True)

    # Strictly causal Validation model (fitted on Train 70% ONLY)
    val_model = Phase2HTCornerModel(l2_reg=0.03).fit(df_train)
    # Neutral baseline kappa fitted on Train 70% neutral predictions ONLY
    neut_train = (df_train["pre_match_mu_home"] + df_train["pre_match_mu_away"]).to_numpy(dtype=float) * val_model.s_2h_
    neut_kappa_2h = _fit_nb_kappa_mle(
        df_train["sh_total_corners"].to_numpy(dtype=float),
        neut_train,
        low=6.0,
        high=Phase2HTCornerModel.MAX_TOTAL_KAPPA_2H,
    )

    # Production model fitted on 100% of verified anchored rows (for live Tab 2 scoring)
    prod_model = Phase2HTCornerModel(l2_reg=0.03).fit(clean_df)

    # Score Train (70%) and Unseen Holdout (30%) using val_model
    eval_parts = []
    for sp_name, sp_df in (("train", df_train), ("holdout", df_holdout)):
        part = sp_df.copy()
        lam_h, lam_a, lam_tot = val_model.predict_df(part)
        neut_tot = (part["pre_match_mu_home"] + part["pre_match_mu_away"]).to_numpy(dtype=float) * val_model.s_2h_
        c1_tot = part["ht_total_corners"].to_numpy(dtype=float)

        part["split"] = sp_name
        part["pred_2h_home"] = lam_h
        part["pred_2h_away"] = lam_a
        part["pred_2h_total"] = lam_tot
        part["pred_kappa_2h"] = float(val_model.kappa_total_)
        part["neutral_2h_total"] = neut_tot
        part["neutral_kappa_2h"] = float(neut_kappa_2h)
        part["pred_p_2h_o45"] = _nb_over_prob_vec(lam_tot, val_model.kappa_total_, 4.5)
        part["neutral_p_2h_o45"] = _nb_over_prob_vec(neut_tot, neut_kappa_2h, 4.5)
        part["pred_p_ft_o95"] = _nb_ft_over_prob_vec(c1_tot, lam_tot, val_model.kappa_total_, 9.5)
        part["neutral_p_ft_o95"] = _nb_ft_over_prob_vec(c1_tot, neut_tot, neut_kappa_2h, 9.5)
        eval_parts.append(part)

    eval_df = pd.concat(eval_parts, ignore_index=True)
    ev_tr = eval_df[eval_df["split"] == "train"]
    ev_ho = eval_df[eval_df["split"] == "holdout"]

    s_tr = _summarize_ht_split("Train (70%)", ev_tr, is_neutral=False)
    s_ho = _summarize_ht_split("Holdout (30% Unseen)", ev_ho, is_neutral=False)
    s_ho_neu = _summarize_ht_split("Holdout Ref (Neutral 2H)", ev_ho, is_neutral=True)
    s_all = _summarize_ht_split("Combined (100%)", eval_df, is_neutral=False)
    split_summary = pd.DataFrame([s_tr, s_ho, s_ho_neu, s_all])

    # Built-in statistical validation gate:
    # 1) >= 300 anchored verified matches
    # 2) Unseen Holdout beats Neutral on BOTH 2H O4.5 Log Loss AND 2H MAE (or FT O9.5 LL)
    ho_ll_gain = float(s_ho["2H O4.5 LL"] - s_ho_neu["2H O4.5 LL"])
    ho_ft_ll_gain = float(s_ho["FT O9.5 LL"] - s_ho_neu["FT O9.5 LL"])
    ho_mae_gain = float(s_ho["2H MAE"] - s_ho_neu["2H MAE"])
    stat_gate_passed = bool(
        (n_total >= 300)
        and np.isfinite(ho_ll_gain)
        and (ho_ll_gain < 0.0)
        and (ho_ft_ll_gain < 0.0 or ho_mae_gain < 0.0)
    )

    feat_keys = ["intercept"] + Phase2HTCornerModel.FEATURES

    def _fmt_prod_effect(fk: str, b_val: float) -> str:
        if fk == "gd_trail_log":
            e1 = (math.exp(b_val * math.log(2.0)) - 1.0) * 100.0
            e2 = (math.exp(b_val * math.log(3.0)) - 1.0) * 100.0
            return f"{e1:+.1f}% (1g) / {e2:+.1f}% (2g+)"
        if fk == "gd_lead":
            e1 = (math.exp(b_val) - 1.0) * 100.0
            e2 = (math.exp(b_val * 2.0) - 1.0) * 100.0
            return f"{e1:+.1f}% (1g) / {e2:+.1f}% (2g+)"
        if fk == "red_1h_net":
            return f"{(math.exp(b_val) - 1.0) * 100.0:+.1f}% (opp red)"
        if fk == "resid_1h_team":
            return f"{(math.exp(b_val * 0.5) - 1.0) * 100.0:+.1f}% (+0.5 log-pace)"
        return f"{(math.exp(b_val) - 1.0) * 100.0:+.1f}%"

    params_df = pd.DataFrame({
        "Parameter": [Phase2HTCornerModel.FEATURE_LABELS[k] for k in feat_keys],
        "Val β (Train 70%)": np.round(val_model.beta_, 4),
        "Prod β (100%)": np.round(prod_model.beta_, 4),
        "Prod Effect": [_fmt_prod_effect(fk, float(b)) for fk, b in zip(feat_keys, prod_model.beta_)],
    })

    disp_df = pd.DataFrame([
        {
            "Distribution": "2H Match Total (2H_H + 2H_A)",
            "Val κ̂ (Train 70%)": round(val_model.kappa_total_, 1),
            "Prod κ̂ (100%)": round(prod_model.kappa_total_, 1),
            "Ref μ": 5.2,
            "Prod VMR": round(1.0 + 5.2 / max(prod_model.kappa_total_, 1.0), 3),
        },
        {
            "Distribution": "2H Single Team (2H_H or 2H_A)",
            "Val κ̂ (Train 70%)": round(val_model.kappa_team_, 1),
            "Prod κ̂ (100%)": round(prod_model.kappa_team_, 1),
            "Ref μ": 2.6,
            "Prod VMR": round(1.0 + 2.6 / max(prod_model.kappa_team_, 1.0), 3),
        },
        {
            "Distribution": "Neutral Baseline 2H Total (Ref)",
            "Val κ̂ (Train 70%)": round(neut_kappa_2h, 1),
            "Prod κ̂ (100%)": round(neut_kappa_2h, 1),
            "Ref μ": 5.2,
            "Prod VMR": round(1.0 + 5.2 / max(neut_kappa_2h, 1.0), 3),
        },
    ])

    return {
        "ready": True,
        "reason": "",
        "anchored_n": n_total,
        "train_n": len(ev_tr),
        "holdout_n": len(ev_ho),
        "train_date_min": str(ev_tr["match_date_utc"].min()),
        "train_date_max": str(ev_tr["match_date_utc"].max()),
        "holdout_date_min": str(ev_ho["match_date_utc"].min()),
        "holdout_date_max": str(ev_ho["match_date_utc"].max()),
        "val_s_2h": float(val_model.s_2h_),
        "prod_s_2h": float(prod_model.s_2h_),
        "stat_gate_passed": stat_gate_passed,
        "val_model": val_model,
        "prod_model": prod_model,
        "neut_kappa_2h": float(neut_kappa_2h),
        "metrics": {
            "ho_mae": float(s_ho["2H MAE"]),
            "ho_neut_mae": float(s_ho_neu["2H MAE"]),
            "ho_ll_45": float(s_ho["2H O4.5 LL"]),
            "ho_neut_ll_45": float(s_ho_neu["2H O4.5 LL"]),
            "ho_auc_45": float(s_ho["2H O4.5 AUC"]),
            "ho_neut_auc_45": float(s_ho_neu["2H O4.5 AUC"]),
            "ho_ft_ll_95": float(s_ho["FT O9.5 LL"]),
            "ho_neut_ft_ll_95": float(s_ho_neu["FT O9.5 LL"]),
            "ho_ft_auc_95": float(s_ho["FT O9.5 AUC"]),
            "ho_neut_ft_auc_95": float(s_ho_neu["FT O9.5 AUC"]),
            "ho_ll_gain": ho_ll_gain,
            "ho_ft_ll_gain": ho_ft_ll_gain,
            "ho_mae_gain": ho_mae_gain,
        },
        "split_summary": split_summary,
        "league_train_summary": _build_ht_league_table(ev_tr),
        "league_holdout_summary": _build_ht_league_table(ev_ho),
        "league_combined_summary": _build_ht_league_table(eval_df),
        "calibration_train_45": _build_ht_calibration_table(ev_tr),
        "calibration_holdout_45": _build_ht_calibration_table(ev_ho),
        "calibration_combined_45": _build_ht_calibration_table(eval_df),
        "params_table": params_df,
        "dispersion_table": disp_df,
        "eval_predictions": eval_df,
    }


@st.cache_resource(show_spinner=False)
def train_phase2_ht_bundle(df_ht: pd.DataFrame, row_count: int, max_date: str) -> dict:
    """Cached wrapper keyed on live Supabase row count + latest match date."""
    _ = (row_count, max_date)
    return _train_phase2_ht_bundle_impl(df_ht)


# ============================================================
# 5. Live Half-Time & In-Play Corner Pricing (Used in Tab 2)
# ============================================================

def normalize_hkjc_live_status(raw_status: str | None) -> str:
    """
    Map raw HKJC / ESPN match status strings into canonical phases:
      'PRE_MATCH', 'FIRSTHALF', 'HALFTIME', 'SECONDHALF', or 'FINISHED'.
    Critically handles HKJC's real Half-Time status ('FIRSTHALFCOMPLETED') and FT ('SECONDHALFCOMPLETED').
    """
    s = str(raw_status or "").strip().upper().replace("-", "_").replace(" ", "_")
    if not s or s in ("PREEVENT", "PRE_MATCH", "PRE", "SCHEDULED", "NOTSTARTED"):
        return "PRE_MATCH"
    if s in ("FIRSTHALFCOMPLETED", "HALFTIME", "HALF_TIME", "HT", "STATUS_HALFTIME", "INTERMISSION", "BREAK"):
        return "HALFTIME"
    if s in ("FIRSTHALF", "FIRST_HALF", "1H", "STATUS_FIRST_HALF", "FIRSTHALFSTARTED"):
        return "FIRSTHALF"
    if s in ("SECONDHALF", "SECOND_HALF", "2H", "STATUS_SECOND_HALF", "SECONDHALFSTARTED"):
        return "SECONDHALF"
    if s in (
        "SECONDHALFCOMPLETED", "FULLTIME", "FULL_TIME", "FT", "FINISHED",
        "MATCHENDED", "MATCH_ENDED", "RESULT", "FINAL",
        "STATUS_FULL_TIME", "STATUS_FINAL_AET", "STATUS_FINAL_PEN",
        "EXTRATIME", "PENALTY", "CANCELLED", "CANCELED", "POSTPONED", "ABANDONED",
    ):
        return "FINISHED"
    if ("FIRST" in s and "COMPLET" in s) or ("HALF" in s and "TIME" in s):
        return "HALFTIME"
    if "SECOND" in s and "COMPLET" in s:
        return "FINISHED"
    if "SECOND" in s:
        return "SECONDHALF"
    if "FIRST" in s:
        return "FIRSTHALF"
    return "PRE_MATCH"


def _format_ht_state_summary(
    hg: int,
    ag: int,
    pre_sup: float | None,
    red_h: int = 0,
    red_a: int = 0,
) -> str:
    gd = int(hg) - int(ag)
    parts = []
    if gd == 0:
        parts.append("Level 0-0" if (hg == 0 and ag == 0) else f"Level {hg}-{ag}")
    elif pre_sup is not None and abs(pre_sup) >= 0.35:
        fav_is_home = pre_sup > 0
        if (fav_is_home and gd < 0) or ((not fav_is_home) and gd > 0):
            parts.append(f"Fav Trails {abs(gd)}")
        else:
            parts.append(f"Fav Leads {abs(gd)}")
    else:
        parts.append(f"H Leads {gd}" if gd > 0 else f"A Leads {abs(gd)}")
    if red_h > 0 and red_a > 0:
        parts.append("Both Red")
    elif red_h > 0:
        parts.append("H Red")
    elif red_a > 0:
        parts.append("A Red")
    return " · ".join(parts)


def price_live_ht_fixture(
    ht_bundle: dict,
    pre_mu_home: float,
    pre_mu_away: float,
    pre_kappa: float,
    pre_sup: float | None,
    match_status: str,
    minute: int,
    home_goals: int,
    away_goals: int,
    curr_total_corners: int | None,
    curr_home_corners: int | None = None,
    curr_away_corners: int | None = None,
    home_red: int = 0,
    away_red: int = 0,
    hkjc_line: float | None = None,
    hkjc_over: float | None = None,
    hkjc_under: float | None = None,
    use_prod: bool = True,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
    min_ev_threshold: float = 3.0,
) -> dict:
    """
    Price a live Big Five match (exact Phase 2 model at HALFTIME; time-scaled estimate during 1H/2H;
    or neutral fallback if Phase 2 stat gate has not passed).
    """
    pre_mu_tot = float(pre_mu_home) + float(pre_mu_away)
    use_phase2 = bool(ht_bundle.get("ready") and ht_bundle.get("stat_gate_passed"))
    p2_model: Phase2HTCornerModel | None = (
        (ht_bundle.get("prod_model") if use_prod else ht_bundle.get("val_model"))
        if use_phase2
        else None
    )
    s_2h = float(p2_model.s_2h_) if p2_model is not None else float(ht_bundle.get("prod_s_2h", DEFAULT_EMPIRICAL_2H_SHARE))
    s_1h = max(0.25, 1.0 - s_2h)

    st_up = normalize_hkjc_live_status(match_status)
    if st_up == "PRE_MATCH":
        # Never add live corners onto a full 90-min pre-match expectation
        c_curr = 0
    elif curr_home_corners is not None and curr_away_corners is not None:
        c_curr = max(0, int(curr_home_corners) + int(curr_away_corners))
    elif curr_total_corners is not None:
        c_curr = max(0, int(curr_total_corners))
    else:
        c_curr = 0

    # 1) Base Phase 2 (or Neutral fallback) full-2H expectation
    if p2_model is not None:
        ht_pred = p2_model.predict_single_ht(
            pre_mu_home=pre_mu_home,
            pre_mu_away=pre_mu_away,
            ht_home_goals=home_goals,
            ht_away_goals=away_goals,
            ht_home_corners=curr_home_corners if st_up == "HALFTIME" else None,
            ht_away_corners=curr_away_corners if st_up == "HALFTIME" else None,
            ht_home_red=home_red,
            ht_away_red=away_red,
        )
        full_2h_h = ht_pred["lam_2h_home"]
        full_2h_a = ht_pred["lam_2h_away"]
        full_2h_tot = ht_pred["lam_2h_total"]
        kap_2h = ht_pred["kappa_2h_total"]
        neut_2h = ht_pred["neutral_2h_total"]
    else:
        full_2h_h = float(pre_mu_home) * s_2h
        full_2h_a = float(pre_mu_away) * s_2h
        full_2h_tot = full_2h_h + full_2h_a
        kap_2h = max(8.0, float(pre_kappa) * s_2h)
        neut_2h = full_2h_tot

    # 2) Scale remaining expectation cleanly by live clock phase
    if st_up == "HALFTIME":
        rem_h, rem_a, rem_tot = full_2h_h, full_2h_a, full_2h_tot
        kap_rem = kap_2h
        neut_rem = neut_2h
        mode_tag = "🎯 HT Model" if p2_model is not None else "⚖️ HT Neutral"
        is_exact_ht = True
    elif st_up == "SECONDHALF":
        # Assume ~48 min of effective 2H play (45 + ~3 min stoppage)
        f_rem = float(np.clip((93.0 - float(minute)) / 48.0, 0.04, 1.0))
        rem_h = full_2h_h * f_rem
        rem_a = full_2h_a * f_rem
        rem_tot = rem_h + rem_a
        kap_rem = max(5.0, kap_2h * f_rem)
        neut_rem = neut_2h * f_rem
        mode_tag = f"🔵 2H Live ({int(minute)}')"
        is_exact_ht = False
    elif st_up == "FIRSTHALF":
        # Remaining 1H neutral + full 2H with score-state effect dampened by elapsed 1H progress
        f_1h_done = float(np.clip(float(minute) / 46.0, 0.0, 1.0))
        f_1h_rem = max(0.0, 1.0 - f_1h_done)
        blend_2h_h = (1.0 - f_1h_done) * (float(pre_mu_home) * s_2h) + f_1h_done * full_2h_h
        blend_2h_a = (1.0 - f_1h_done) * (float(pre_mu_away) * s_2h) + f_1h_done * full_2h_a
        rem_h = float(pre_mu_home) * s_1h * f_1h_rem + blend_2h_h
        rem_a = float(pre_mu_away) * s_1h * f_1h_rem + blend_2h_a
        rem_tot = rem_h + rem_a
        rem_frac_ft = s_1h * f_1h_rem + s_2h
        kap_rem = max(8.0, float(pre_kappa) * rem_frac_ft)
        neut_rem = pre_mu_tot * rem_frac_ft
        mode_tag = f"🔵 1H Live ({int(minute)}')"
        is_exact_ht = False
    else:
        # Pre-match preview: show full pre-match anchor (or 0-0 HT what-if)
        rem_h, rem_a, rem_tot = float(pre_mu_home), float(pre_mu_away), pre_mu_tot
        kap_rem = max(8.0, float(pre_kappa))
        neut_rem = pre_mu_tot
        mode_tag = "⚪ Pre-Match"
        is_exact_ht = False

    proj_ft = c_curr + rem_tot
    delta_vs_neut = rem_tot - neut_rem
    ht_state_lbl = _format_ht_state_summary(home_goals, away_goals, pre_sup, home_red, away_red)

    # 3) Price HKJC Live Full-Time Corner Line
    has_line = hkjc_line is not None and pd.notna(hkjc_line) and float(hkjc_line) > 0
    has_o = hkjc_over is not None and pd.notna(hkjc_over) and float(hkjc_over) > 1.0
    has_u = hkjc_under is not None and pd.notna(hkjc_under) and float(hkjc_under) > 1.0

    p_o = p_u = p_push = fair_o = fair_u = np.nan
    best_side = None
    best_ev = best_prob = best_odds = best_fair = np.nan
    hkjc_vs_fair = "—"

    if has_line:
        ln_ft = float(hkjc_line)
        ln_rem = ln_ft - float(c_curr)
        if ln_rem < 0.0:
            p_o, p_u, p_push, fair_o, fair_u = 1.0, 0.0, 0.0, 1.00, np.nan
        elif abs(ln_rem) < 1e-6:
            p_o, p_u, p_push, fair_o, fair_u = PolyUNegBinCornerModel.fair_odds_for_line(rem_tot, kap_rem, 0.0)
        else:
            p_o, p_u, p_push, fair_o, fair_u = PolyUNegBinCornerModel.fair_odds_for_line(rem_tot, kap_rem, ln_rem)

        ev_o = calculate_ev(p_o, float(hkjc_over), p_push) if has_o else np.nan
        ev_u = calculate_ev(p_u, float(hkjc_under), p_push) if has_u else np.nan

        if has_o and (not has_u or ev_o >= ev_u):
            best_side, best_ev, best_prob, best_odds, best_fair = "Over", ev_o, p_o, float(hkjc_over), fair_o
        elif has_u:
            best_side, best_ev, best_prob, best_odds, best_fair = "Under", ev_u, p_u, float(hkjc_under), fair_u

        if best_side is not None and pd.notna(best_fair):
            hkjc_vs_fair = f"🟢{best_fair:.2f}" if best_odds >= best_fair else f"🔴{best_fair:.2f}"

    if best_side is not None and pd.notna(best_ev):
        staking = calculate_staking(
            best_prob,
            best_odds,
            best_ev,
            push_prob=float(p_push) if pd.notna(p_push) else 0.0,
            flat_unit=flat_unit,
            bankroll=bankroll,
            sizing_mode=sizing_mode,
            min_ev_threshold=min_ev_threshold,
        )
        side_chr = "b" if best_side == "Over" else "s"
        if staking["is_play"]:
            prefix = "🎯 HT" if is_exact_ht else ("🔵 Live" if st_up in ("FIRSTHALF", "SECONDHALF") else "⚪ Pre")
            signal = f"{prefix} {float(hkjc_line):.1f}{side_chr} BUY ({staking['confidence_tier']})"
        else:
            signal = "PASS"
    else:
        staking = {
            "is_play": False,
            "confidence_tier": "Awaiting HKJC",
            "kelly_pct": 0.0,
            "flat_stake": 0.0,
            "conf_stake": 0.0,
        }
        signal = "Awaiting HKJC"

    # Build clean FT-aligned Fair Odds Ladder around projected FT total
    base_rem = max(0.5, math.floor(rem_tot) - 1.5)
    rem_lines = tuple(base_rem + k for k in range(5))
    ladder = PolyUNegBinCornerModel.fair_odds_ladder(rem_tot, kap_rem, lines=rem_lines)
    ladder = ladder.rename(columns={"Line": "Rem Needed"})
    ladder.insert(0, "FT Match Line", [c_curr + ln for ln in rem_lines])

    return {
        "mode_tag": mode_tag,
        "is_exact_ht": is_exact_ht,
        "used_phase2": p2_model is not None,
        "ht_state_lbl": ht_state_lbl,
        "curr_corners": c_curr,
        "rem_home": rem_h,
        "rem_away": rem_a,
        "rem_total": rem_tot,
        "proj_ft_total": proj_ft,
        "delta_vs_neut": delta_vs_neut,
        "kappa_rem": kap_rem,
        "p_over": p_o,
        "p_under": p_u,
        "p_push": p_push,
        "fair_over": fair_o,
        "fair_under": fair_u,
        "best_side": best_side,
        "best_ev": best_ev,
        "best_prob": best_prob,
        "best_odds": best_odds,
        "best_fair": best_fair,
        "hkjc_vs_fair": hkjc_vs_fair,
        "signal": signal,
        "staking": staking,
        "ladder": ladder,
    }


# ============================================================
# 6. Real Live HKJC Half-Time ROI% Grader (ROI Gate: 0 -> 100)
# ============================================================

def evaluate_real_hkjc_ht_roi(
    df_ht: pd.DataFrame,
    ht_bundle: dict,
    min_ev_pct: float = 3.0,
    flat_unit: float = 100.0,
) -> dict:
    """
    Grade Phase 2 Half-Time model against REAL logged live HKJC CHL odds in `match_ht_ft_stats`
    once ESPN has verified FT corners (`split_verified = True`).
    Uses strictly causal `val_model` (Train 70% only) whenever the match date is after `train_date_max`
    to prevent in-sample peeking.
    """
    empty_res = {
        "logged_total": 0,
        "settled_n": 0,
        "pending_n": 0,
        "avg_margin_pct": np.nan,
        "summary_df": pd.DataFrame(),
        "matches_df": pd.DataFrame(),
    }
    if df_ht is None or df_ht.empty or "hkjc_logged" not in df_ht.columns:
        return empty_res

    logged_df = df_ht[df_ht["hkjc_logged"].fillna(False).astype(bool)].copy()
    logged_total = len(logged_df)
    if logged_total == 0:
        return empty_res

    if not ht_bundle.get("ready"):
        return {**empty_res, "logged_total": logged_total, "pending_n": logged_total}

    clean_all = prepare_ht_training_frame(logged_df)
    if clean_all.empty:
        return {**empty_res, "logged_total": logged_total, "pending_n": logged_total}

    for col in ("ht_hkjc_line", "ht_hkjc_over", "ht_hkjc_under"):
        if col in clean_all.columns:
            clean_all[col] = pd.to_numeric(clean_all[col], errors="coerce")
        else:
            clean_all[col] = np.nan

    valid_odds = clean_all["ht_hkjc_line"].notna() & (
        (clean_all["ht_hkjc_over"] > 1.0) | (clean_all["ht_hkjc_under"] > 1.0)
    )
    sub = clean_all[valid_odds].copy()
    if sub.empty:
        return {**empty_res, "logged_total": logged_total, "pending_n": logged_total}

    val_model: Phase2HTCornerModel = ht_bundle["val_model"]
    prod_model: Phase2HTCornerModel = ht_bundle["prod_model"]
    train_cut_date = str(ht_bundle.get("train_date_max") or "")

    margins = []
    match_rows = []
    for row in sub.itertuples(index=False):
        dt_s = str(getattr(row, "match_date_utc", ""))[:10]
        # Prefer out-of-sample val_model for matches after Train 70% cutoff
        m_use = val_model if (not train_cut_date or dt_s > train_cut_date) else prod_model

        pred = m_use.predict_single_ht(
            pre_mu_home=float(row.pre_match_mu_home),
            pre_mu_away=float(row.pre_match_mu_away),
            ht_home_goals=int(row.ht_home_goals),
            ht_away_goals=int(row.ht_away_goals),
            ht_home_corners=int(row.ht_home_corners),
            ht_away_corners=int(row.ht_away_corners),
            ht_home_red=int(getattr(row, "red_1h_h", 0) or 0),
            ht_away_red=int(getattr(row, "red_1h_a", 0) or 0),
        )
        c1_tot = int(row.ht_home_corners) + int(row.ht_away_corners)
        ft_tot = int(row.ft_home_corners) + int(row.ft_away_corners)
        ln_ft = float(row.ht_hkjc_line)
        ov = float(row.ht_hkjc_over) if pd.notna(row.ht_hkjc_over) and float(row.ht_hkjc_over) > 1.0 else np.nan
        un = float(row.ht_hkjc_under) if pd.notna(row.ht_hkjc_under) and float(row.ht_hkjc_under) > 1.0 else np.nan
        if pd.notna(ov) and pd.notna(un):
            margins.append(((1.0 / ov) + (1.0 / un) - 1.0) * 100.0)

        ln_rem = ln_ft - float(c1_tot)
        if ln_rem < 0.0:
            p_o, p_u, p_push = 1.0, 0.0, 0.0
        else:
            p_o, p_u, p_push, _, _ = PolyUNegBinCornerModel.fair_odds_for_line(
                pred["lam_2h_total"], pred["kappa_2h_total"], max(0.0, ln_rem)
            )
        ev_o = calculate_ev(p_o, ov, p_push) if pd.notna(ov) else np.nan
        ev_u = calculate_ev(p_u, un, p_push) if pd.notna(un) else np.nan
        if pd.notna(ev_o) and (pd.isna(ev_u) or ev_o >= ev_u):
            side, best_ev, best_p, odds = "Over", ev_o, p_o, ov
        elif pd.notna(ev_u):
            side, best_ev, best_p, odds = "Under", ev_u, p_u, un
        else:
            continue

        gr = grade_bet_outcome(side, ln_ft, ft_tot, odds, flat_unit, flat_unit)
        match_rows.append({
            "Date": dt_s,
            "League": str(row.league),
            "Match": f"{row.home_team} vs {row.away_team}",
            "HT Score": f"{int(row.ht_home_goals)}-{int(row.ht_away_goals)}",
            "1H C": c1_tot,
            "FT C": ft_tot,
            "Proj FT": round(c1_tot + pred["lam_2h_total"], 2),
            "HKJC Line": round(ln_ft, 2),
            "Pick": f"{side} {ln_ft:.1f}",
            "Odds": round(odds, 2),
            "Model P%": round(best_p * 100.0, 1),
            "EV %": round(best_ev, 2),
            "Status": gr["status"],
            "Flat P/L": round(float(gr["flat_pnl"]), 2),
        })

    if not match_rows:
        return {**empty_res, "logged_total": logged_total, "pending_n": logged_total}

    mdf = pd.DataFrame(match_rows).sort_values(["Date", "League", "Match"], ascending=[False, True, True]).reset_index(drop=True)

    def _agg_slice(lbl: str, df_s: pd.DataFrame) -> dict:
        if df_s.empty:
            return {
                "Bucket": lbl,
                "Bets": 0,
                "W-L-P": "0-0-0",
                "Win %": "—",
                "Avg Odds": np.nan,
                "Avg EV %": np.nan,
                "Flat P/L": 0.0,
                "Flat ROI %": np.nan,
            }
        w = int((df_s["Status"] == "Win").sum())
        l = int((df_s["Status"] == "Loss").sum())
        p = int((df_s["Status"] == "Push").sum())
        staked = float(len(df_s)) * float(flat_unit)
        pnl = float(df_s["Flat P/L"].sum())
        wr = (w / max(w + l, 1)) * 100.0
        return {
            "Bucket": lbl,
            "Bets": len(df_s),
            "W-L-P": f"{w}-{l}-{p}",
            "Win %": f"{wr:.1f}%",
            "Avg Odds": round(float(df_s["Odds"].mean()), 2),
            "Avg EV %": round(float(df_s["EV %"].mean()), 2),
            "Flat P/L": round(pnl, 2),
            "Flat ROI %": round((pnl / staked) * 100.0, 2) if staked > 0 else np.nan,
        }

    core_non_epl = mdf["League"].isin(["La Liga", "Serie A", "Bundesliga"])
    summary_rows = [
        _agg_slice("All Settled Live HKJC (Best Side)", mdf),
        _agg_slice("Positive Edge (EV > 0%)", mdf[mdf["EV %"] > 0.0]),
        _agg_slice(f"Actionable +EV ≥ {min_ev_pct:.1f}%", mdf[mdf["EV %"] >= float(min_ev_pct)]),
        _agg_slice("High-Edge +EV ≥ 6.0%", mdf[mdf["EV %"] >= 6.0]),
        _agg_slice(f"Core Non-EPL +EV ≥ {min_ev_pct:.1f}%", mdf[core_non_epl & (mdf["EV %"] >= float(min_ev_pct))]),
    ]

    return {
        "logged_total": logged_total,
        "settled_n": len(mdf),
        "pending_n": max(0, logged_total - len(mdf)),
        "avg_margin_pct": round(float(np.mean(margins)), 2) if margins else np.nan,
        "summary_df": pd.DataFrame(summary_rows),
        "matches_df": mdf,
    }
