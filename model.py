from __future__ import annotations

import difflib
import io
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom


try:
    HKT_TZ = ZoneInfo("Asia/Hong_Kong")
except Exception:
    HKT_TZ = timezone(timedelta(hours=8))


def now_hkt():
    return datetime.now(HKT_TZ)


LEAGUE_CONFIG = {
    "EPL": {"fd_code": "E0", "odds_key": "soccer_epl", "espn_slug": "eng.1"},
    "La Liga": {"fd_code": "SP1", "odds_key": "soccer_spain_la_liga", "espn_slug": "esp.1"},
    "Serie A": {"fd_code": "I1", "odds_key": "soccer_italy_serie_a", "espn_slug": "ita.1"},
    "Bundesliga": {"fd_code": "D1", "odds_key": "soccer_germany_bundesliga", "espn_slug": "ger.1"},
    "Ligue 1": {"fd_code": "F1", "odds_key": "soccer_france_ligue_one", "espn_slug": "fra.1"},
}

DEFAULT_SEASONS = ("2324", "2425", "2526", "2627")

_K_GRID = np.arange(16, dtype=float)
_LOG_FACT = gammaln(_K_GRID + 1.0)


# ============================================================
# 0. Team Name Normalization (Odds API -> football-data.co.uk)
# ============================================================

TEAM_NAME_ALIASES = {
    # EPL
    "manchester united": "Man United",
    "manchester utd": "Man United",
    "man utd": "Man United",
    "manchester city": "Man City",
    "nottingham forest": "Nott'm Forest",
    "nottm forest": "Nott'm Forest",
    "newcastle united": "Newcastle",
    "tottenham hotspur": "Tottenham",
    "wolverhampton wanderers": "Wolves",
    "west ham united": "West Ham",
    "brighton and hove albion": "Brighton",
    "brighton hove albion": "Brighton",
    "leicester city": "Leicester",
    "leeds united": "Leeds",
    "ipswich town": "Ipswich",
    "hull city": "Hull",
    "coventry city": "Coventry",
    "luton town": "Luton",
    "sheffield united": "Sheffield United",
    "afc bournemouth": "Bournemouth",
    "crystal palace": "Crystal Palace",
    "aston villa": "Aston Villa",
    "sunderland afc": "Sunderland",
    "burnley fc": "Burnley",
    "west bromwich albion": "West Brom",
    "blackburn rovers": "Blackburn",
    # La Liga
    "atletico madrid": "Ath Madrid",
    "atletico de madrid": "Ath Madrid",
    "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao",
    "real betis": "Betis",
    "real sociedad": "Sociedad",
    "celta vigo": "Celta",
    "rc celta": "Celta",
    "rc celta de vigo": "Celta",
    "deportivo alaves": "Alaves",
    "alaves": "Alaves",
    "deportivo": "La Coruna",
    "deportivo la coruna": "La Coruna",
    "deportivo de la coruna": "La Coruna",
    "malaga cf": "Malaga",
    "espanyol": "Espanol",
    "rcd espanyol": "Espanol",
    "rcd mallorca": "Mallorca",
    "rayo vallecano": "Vallecano",
    "ca osasuna": "Osasuna",
    "ud las palmas": "Las Palmas",
    "cd leganes": "Leganes",
    "real valladolid": "Valladolid",
    "real oviedo": "Oviedo",
    "elche cf": "Elche",
    "levante ud": "Levante",
    "racing santander": "Santander",
    "racing de santander": "Santander",
    "real racing club": "Santander",
    "girona fc": "Girona",
    "getafe cf": "Getafe",
    "sevilla fc": "Sevilla",
    "valencia cf": "Valencia",
    "villarreal cf": "Villarreal",
    # Serie A
    "ac milan": "Milan",
    "inter milan": "Inter",
    "internazionale": "Inter",
    "as roma": "Roma",
    "ss lazio": "Lazio",
    "hellas verona": "Verona",
    "ssc napoli": "Napoli",
    "atalanta bc": "Atalanta",
    "acf fiorentina": "Fiorentina",
    "bologna fc": "Bologna",
    "torino fc": "Torino",
    "udinese calcio": "Udinese",
    "genoa cfc": "Genoa",
    "cagliari calcio": "Cagliari",
    "us lecce": "Lecce",
    "parma calcio 1913": "Parma",
    "como 1907": "Como",
    "venezia fc": "Venezia",
    "ac monza": "Monza",
    "empoli fc": "Empoli",
    "us sassuolo": "Sassuolo",
    "sassuolo calcio": "Sassuolo",
    "pisa sc": "Pisa",
    "us cremonese": "Cremonese",
    # Bundesliga
    "bayern munich": "Bayern Munich",
    "fc bayern munich": "Bayern Munich",
    "fc bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund",
    "bayer leverkusen": "Leverkusen",
    "bayer 04 leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt",
    "borussia monchengladbach": "M'gladbach",
    "borussia m gladbach": "M'gladbach",
    "vfb stuttgart": "Stuttgart",
    "vfl wolfsburg": "Wolfsburg",
    "1 fsv mainz 05": "Mainz",
    "fsv mainz 05": "Mainz",
    "sc freiburg": "Freiburg",
    "fc augsburg": "Augsburg",
    "tsg hoffenheim": "Hoffenheim",
    "tsg 1899 hoffenheim": "Hoffenheim",
    "sv werder bremen": "Werder Bremen",
    "1 fc union berlin": "Union Berlin",
    "union berlin": "Union Berlin",
    "1 fc heidenheim": "Heidenheim",
    "1 fc heidenheim 1846": "Heidenheim",
    "fc st pauli": "St Pauli",
    "st pauli": "St Pauli",
    "vfl bochum": "Bochum",
    "holstein kiel": "Holstein Kiel",
    "1 fc koln": "FC Koln",
    "fc koln": "FC Koln",
    "fc cologne": "FC Koln",
    "hamburger sv": "Hamburg",
    "hamburg": "Hamburg",
    "sv elversberg": "Elversberg",
    "fortuna dusseldorf": "Dusseldorf",
    "fc schalke 04": "Schalke 04",
    # Ligue 1
    "paris saint germain": "Paris SG",
    "psg": "Paris SG",
    "olympique marseille": "Marseille",
    "olympique de marseille": "Marseille",
    "olympique lyonnais": "Lyon",
    "olympique lyon": "Lyon",
    "as monaco": "Monaco",
    "losc lille": "Lille",
    "ogc nice": "Nice",
    "rc lens": "Lens",
    "rc strasbourg": "Strasbourg",
    "rc strasbourg alsace": "Strasbourg",
    "stade rennais": "Rennes",
    "stade brestois 29": "Brest",
    "stade brestois": "Brest",
    "stade de reims": "Reims",
    "as saint etienne": "St Etienne",
    "saint etienne": "St Etienne",
    "aj auxerre": "Auxerre",
    "le havre ac": "Le Havre",
    "toulouse fc": "Toulouse",
    "fc nantes": "Nantes",
    "montpellier hsc": "Montpellier",
    "angers sco": "Angers",
    "fc metz": "Metz",
    "fc lorient": "Lorient",
}


def _clean_name_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text).strip().lower()
    return text


def normalize_team_name(raw_name: str, known_teams=None) -> tuple[str, bool]:
    """Map bookmaker/API team names onto football-data.co.uk canonical names."""
    known = list(known_teams or [])
    if raw_name in known:
        return raw_name, True

    key = _clean_name_key(raw_name)
    known_by_key = {_clean_name_key(t): t for t in known}

    if key in known_by_key:
        return known_by_key[key], True

    alias = TEAM_NAME_ALIASES.get(key)
    if alias:
        if not known or alias in known:
            return alias, (alias in known)
        alias_key = _clean_name_key(alias)
        if alias_key in known_by_key:
            return known_by_key[alias_key], True

    if known:
        matches = difflib.get_close_matches(key, list(known_by_key.keys()), n=1, cutoff=0.68)
        if matches:
            return known_by_key[matches[0]], True

    return alias or str(raw_name).strip(), False


# ============================================================
# 1. Shin & Multiplicative Margin Removal + TG / SUP Extraction
# ============================================================

def devig_multiplicative(odds):
    inv = np.asarray([1.0 / float(o) for o in odds], dtype=float)
    return inv / inv.sum()


def devig_shin(odds):
    inv = np.asarray([1.0 / float(o) for o in odds], dtype=float)
    pi = inv.sum()
    if pi <= 1.0 or np.any(inv >= 1.0):
        return inv / pi

    def shin_probs(z):
        return (np.sqrt(z**2 + 4.0 * (1.0 - z) * (inv**2) / pi) - z) / (2.0 * (1.0 - z))

    try:
        z_star = brentq(lambda z: shin_probs(z).sum() - 1.0, 1e-9, 0.9999)
        return shin_probs(z_star)
    except ValueError:
        return inv / pi


def _poisson_under_and_push(lam_total, single_line):
    pmf = np.exp(_K_GRID * np.log(lam_total) - lam_total - _LOG_FACT)
    if abs(single_line - round(single_line)) < 1e-6:
        c = int(round(single_line))
        p_under = float(pmf[:c].sum()) if c > 0 else 0.0
        p_push = float(pmf[c]) if 0 <= c < len(pmf) else 0.0
        return p_under, p_push
    c_floor = int(np.floor(single_line))
    p_under = float(pmf[: c_floor + 1].sum()) if c_floor >= 0 else 0.0
    return p_under, 0.0


def extract_tg_sup(had_odds, ou_odds, goal_line=2.5) -> tuple[float, float]:
    """Reverse-engineer implied Total Goals (TG) and Home Supremacy (SUP) using Shin devigging on both markets."""
    p_H, p_D, p_A = devig_shin(had_odds)
    p_O, p_L = devig_shin(ou_odds)

    c1 = np.floor(goal_line * 2.0) / 2.0
    c2 = np.ceil(goal_line * 2.0) / 2.0

    lt0 = float(np.clip(goal_line + 0.15 + 2.0 * (p_O - 0.5), 0.7, 5.5))
    sup0 = float(np.clip(2.4 * (p_H - p_A), -lt0 + 0.3, lt0 - 0.3))
    x0 = [max(0.15, 0.5 * (lt0 + sup0)), max(0.15, 0.5 * (lt0 - sup0))]

    def loss(params):
        l1, l2 = params
        pmf1 = np.exp(_K_GRID * np.log(l1) - l1 - _LOG_FACT)
        pmf2 = np.exp(_K_GRID * np.log(l2) - l2 - _LOG_FACT)
        mat = np.outer(pmf1, pmf2)
        p_H_hat = np.tril(mat, k=-1).sum()
        p_D_hat = np.trace(mat)

        lt = l1 + l2
        u1, push1 = _poisson_under_and_push(lt, c1)
        if abs(c1 - c2) < 1e-6:
            p_u_eff, p_push = u1, push1
        else:
            u2, push2 = _poisson_under_and_push(lt, c2)
            p_u_eff = 0.5 * (u1 + u2)
            p_push = 0.5 * (push1 + push2)

        p_L_hat = p_u_eff / max(1.0 - p_push, 1e-6)
        return (p_H - p_H_hat) ** 2 + (p_D - p_D_hat) ** 2 + (p_L - p_L_hat) ** 2

    res = minimize(
        loss,
        x0=x0,
        method="L-BFGS-B",
        bounds=[(0.05, 8.0), (0.05, 8.0)],
        options={"maxiter": 50, "ftol": 1e-6},
    )
    l1_hat, l2_hat = res.x if np.all(np.isfinite(res.x)) else (x0[0], x0[1])
    return float(l1_hat + l2_hat), float(l1_hat - l2_hat)


# ============================================================
# 2. League Target Encoding (Optional Exponential Time-Decay)
# ============================================================

def mle_nb_kappa(y, kappa_cap=80.0, weights=None) -> float:
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w_sum = float(w.sum())
    if len(y) < 5 or w_sum <= 0:
        return kappa_cap
    mu = float(np.sum(w * y) / w_sum)
    if mu <= 0:
        return kappa_cap

    w_sq_sum = float(np.sum(w ** 2))
    denom = max(w_sum - (w_sq_sum / w_sum), 1e-9)
    var_w = float(np.sum(w * (y - mu) ** 2) / denom)
    if var_w <= mu:
        return kappa_cap

    def neg_ll(log_k):
        k = np.exp(log_k)
        ll = (
            gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            + k * (np.log(k) - np.log(mu + k))
            + y * (np.log(mu) - np.log(mu + k))
        )
        return -float(np.sum(w * ll))

    res = minimize_scalar(neg_ll, bounds=(np.log(5.0), np.log(kappa_cap)), method="bounded")
    return float(np.exp(res.x))


def mle_cond_nb_kappa(y, lam, kappa_cap=80.0, kappa_min=5.0) -> float:
    """Conditional Negative Binomial dispersion MLE on (y_i | lam_i) residuals."""
    y = np.asarray(y, dtype=float)
    lam = np.clip(np.asarray(lam, dtype=float), 0.1, None)
    if len(y) < 10:
        return min(40.0, kappa_cap)
    excess = float(np.mean((y - lam) ** 2 - lam))
    if excess <= 0.0:
        return kappa_cap

    def neg_ll(log_k):
        k = np.exp(log_k)
        ll = (
            gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            + k * (np.log(k) - np.log(lam + k))
            + y * (np.log(lam) - np.log(lam + k))
        )
        return -float(np.sum(ll))

    res = minimize_scalar(neg_ll, bounds=(np.log(kappa_min), np.log(kappa_cap)), method="bounded")
    return float(np.exp(res.x))


class LeagueTargetEncoder:
    def __init__(self, m_mean=35.0, m_shape=100.0, kappa_cap=80.0):
        self.m_mean = m_mean
        self.m_shape = m_shape
        self.kappa_cap = kappa_cap

    def fit(
        self,
        pretrain_df,
        league_col="league",
        target_col="total_corners",
        half_life_days=None,
        ref_date=None,
        compute_shape=True,
    ):
        y_all = pretrain_df[target_col].to_numpy(dtype=float)
        if half_life_days is not None and half_life_days > 0 and "Date" in pretrain_df.columns:
            ref_dt = pd.to_datetime(ref_date) if ref_date is not None else pretrain_df["Date"].max()
            days_ago = (ref_dt - pretrain_df["Date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
            w_all = 0.5 ** (days_ago / float(half_life_days))
        else:
            w_all = np.ones_like(y_all, dtype=float)

        w_sum_all = max(float(w_all.sum()), 1e-9)
        mu_all = float(np.sum(w_all * y_all) / w_sum_all)
        self.global_log_mean_ = float(np.log(max(mu_all, 1e-3)))
        self.global_log_kappa_ = (
            float(np.log(mle_nb_kappa(y_all, kappa_cap=self.kappa_cap, weights=w_all)))
            if compute_shape
            else float(np.log(50.0))
        )
        self.mean_map_ = {}
        self.shape_map_ = {}

        work = pretrain_df[[league_col, target_col]].copy()
        work["_w"] = w_all
        for lg, grp in work.groupby(league_col):
            yk = grp[target_col].to_numpy(dtype=float)
            wk = grp["_w"].to_numpy(dtype=float)
            wk_sum = max(float(wk.sum()), 1e-9)
            n_eff_kish = float((wk_sum ** 2) / max(float(np.sum(wk ** 2)), 1e-12))
            # Use min(Kish n_eff, decayed match-equivalents wk_sum) so stale prior-season weights
            # across a 90-day summer break shrink properly toward the current global mean.
            n_eff_mean = min(n_eff_kish, wk_sum)
            lm = float(np.log(max(float(np.sum(wk * yk) / wk_sum), 1e-3)))
            self.mean_map_[lg] = (n_eff_mean * lm + self.m_mean * self.global_log_mean_) / (n_eff_mean + self.m_mean)
            if compute_shape:
                lk = float(np.log(mle_nb_kappa(yk, kappa_cap=self.kappa_cap, weights=wk)))
                self.shape_map_[lg] = (n_eff_kish * lk + self.m_shape * self.global_log_kappa_) / (n_eff_kish + self.m_shape)
            else:
                self.shape_map_[lg] = self.global_log_kappa_
        return self

    def transform(self, df, league_col="league"):
        out = df.copy()
        out["enc_league_mean"] = out[league_col].map(self.mean_map_).fillna(self.global_log_mean_)
        out["enc_league_shape"] = out[league_col].map(self.shape_map_).fillna(self.global_log_kappa_)
        return out


# ============================================================
# 3. PolyU Offset-Anchored NB Model (Analytic Grad + Cond. κ)
# ============================================================

_LOG_TG_REF = float(np.log(2.65))
_DEFAULT_BASES = {
    "home_for": 5.4,
    "home_ag": 4.4,
    "away_for": 4.4,
    "away_ag": 5.4,
    "home_shots_for": 13.8,
    "home_shots_ag": 11.2,
    "away_shots_for": 11.2,
    "away_shots_ag": 13.8,
}


class PolyUNegBinCornerModel:
    """
    Shared Team-Corner Negative Binomial model (8 mean params on 2N stacked HC/AC rows):
      log(lam_team) = offset_{lg,venue} + b0 + b1*log_TG_c + b2*SUP_team + b3*SUP_team^2
                      + b4*log_c_for_rel + b5*log_opp_c_ag_rel
                      + b6*log_s_for_rel + b7*log_opp_s_ag_rel
    Predicts calibrated Home (lam_H) and Away (lam_A) corners separately, sums lam_tot = lam_H + lam_A,
    and fits league conditional total-match dispersion kappa_tot on (HC + AC | lam_H + lam_A)
    to absorb negative HC/AC correlation cleanly.
    """

    def __init__(self, l2_reg=0.5, m_kappa=120.0, kappa_cap=80.0):
        self.l2_reg = l2_reg
        self.m_kappa = m_kappa
        self.kappa_cap = kappa_cap
        self.mean_features = [
            "log_TG_c",
            "SUP_team",
            "SUP_team_sq",
            "log_c_for_rel",
            "log_opp_c_ag_rel",
            "log_s_for_rel",
            "log_opp_s_ag_rel",
        ]
        self.shape_features = ["cond_league_kappa"]

    def _safe_log_ratio(self, num_col, base_col, fallback_num, fallback_base):
        num = np.clip(np.asarray(num_col, dtype=float), 0.1, None)
        den = np.clip(np.asarray(base_col, dtype=float), 0.1, None)
        num = np.where(np.isfinite(num), num, fallback_num)
        den = np.where(np.isfinite(den), den, fallback_base)
        return np.clip(np.log(num / den), -1.5, 1.5)

    def _build_team_matrices(self, df):
        n = len(df)
        work = df

        def _col(name, default_val):
            if name in work.columns:
                arr = pd.to_numeric(work[name], errors="coerce").to_numpy(dtype=float)
                return np.where(np.isfinite(arr), arr, default_val)
            return np.full(n, default_val, dtype=float)

        tg = np.clip(_col("TG", 2.65), 0.25, None)
        sup = _col("SUP", 0.0)
        log_tg_c = np.log(tg) - _LOG_TG_REF

        # Anchor Home & Away league offsets so their sum equals exp(enc_league_mean)
        tot_anchor = np.exp(np.clip(_col("enc_league_mean", np.log(9.75)), 1.0, 3.5))
        lg_hf = np.clip(_col("lg_hf_base", 5.4), 0.5, None)
        lg_af = np.clip(_col("lg_af_base", 4.4), 0.5, None)
        h_share = lg_hf / (lg_hf + lg_af)
        off_h = np.log(np.clip(tot_anchor * h_share, 0.5, None))
        off_a = np.log(np.clip(tot_anchor * (1.0 - h_share), 0.5, None))

        log_hf_rel = self._safe_log_ratio(_col("home_for", 5.4), lg_hf, 5.4, 5.4)
        log_ha_rel = self._safe_log_ratio(_col("home_ag", 4.4), _col("lg_ha_base", 4.4), 4.4, 4.4)
        log_af_rel = self._safe_log_ratio(_col("away_for", 4.4), lg_af, 4.4, 4.4)
        log_aa_rel = self._safe_log_ratio(_col("away_ag", 5.4), _col("lg_aa_base", 5.4), 5.4, 5.4)

        log_hsf_rel = self._safe_log_ratio(_col("home_shots_for", 13.8), _col("lg_hsf_base", 13.8), 13.8, 13.8)
        log_hsa_rel = self._safe_log_ratio(_col("home_shots_ag", 11.2), _col("lg_hsa_base", 11.2), 11.2, 11.2)
        log_asf_rel = self._safe_log_ratio(_col("away_shots_for", 11.2), _col("lg_asf_base", 11.2), 11.2, 11.2)
        log_asa_rel = self._safe_log_ratio(_col("away_shots_ag", 13.8), _col("lg_asa_base", 13.8), 13.8, 13.8)

        sup_sq = sup * sup
        X_h = np.column_stack([
            np.ones(n),
            log_tg_c,
            sup,
            sup_sq,
            log_hf_rel,
            log_aa_rel,
            log_hsf_rel,
            log_asa_rel,
        ])
        X_a = np.column_stack([
            np.ones(n),
            log_tg_c,
            -sup,
            sup_sq,
            log_af_rel,
            log_ha_rel,
            log_asf_rel,
            log_hsa_rel,
        ])
        return X_h, off_h, X_a, off_a

    def _fit_beta(self, X_m, offset, y, kap_vec, beta0=None):
        p_m = X_m.shape[1]
        if beta0 is None:
            beta0 = np.zeros(p_m)

        def loss_and_grad(beta):
            eta = np.clip(offset + X_m @ beta, -4.0, 4.5)
            lam = np.exp(eta)
            ll = (
                gammaln(y + kap_vec) - gammaln(kap_vec) - gammaln(y + 1.0)
                + kap_vec * (np.log(kap_vec) - np.log(lam + kap_vec))
                + y * (np.log(lam) - np.log(lam + kap_vec))
            )
            pen = 0.5 * self.l2_reg * float(np.sum(beta[1:] ** 2))
            d_nll_d_eta = (kap_vec * (lam - y)) / (lam + kap_vec)
            grad = X_m.T @ d_nll_d_eta
            grad[1:] += self.l2_reg * beta[1:]
            return -float(np.sum(ll)) + pen, grad

        res = minimize(loss_and_grad, beta0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
        if not np.all(np.isfinite(res.x)):
            raise RuntimeError(f"Optimization failed: {res.message}")
        return res.x

    def _estimate_cond_kappas(self, leagues, y, lam, kappa_cap=None):
        cap = self.kappa_cap if kappa_cap is None else kappa_cap
        g_kap = mle_cond_nb_kappa(y, lam, kappa_cap=cap)
        g_lk = float(np.log(g_kap))
        lk_map = {}
        tmp = pd.DataFrame({"league": leagues, "y": y, "lam": lam})
        for lg, grp in tmp.groupby("league"):
            n_k = len(grp)
            k_lg = mle_cond_nb_kappa(grp["y"].to_numpy(), grp["lam"].to_numpy(), kappa_cap=cap)
            lk_lg = float(np.log(k_lg))
            lk_map[lg] = (n_k * lk_lg + self.m_kappa * g_lk) / (n_k + self.m_kappa)
        return g_lk, lk_map

    def fit(self, train_df, target_col="total_corners"):
        X_h, off_h, X_a, off_a = self._build_team_matrices(train_df)
        X_stack = np.vstack([X_h, X_a])
        off_stack = np.concatenate([off_h, off_a])
        y_team = np.concatenate([
            train_df["HC"].to_numpy(dtype=float),
            train_df["AC"].to_numpy(dtype=float),
        ])
        leagues = train_df["league"].to_numpy()
        leagues_stack = np.concatenate([leagues, leagues])

        # Stage 1: Alternating MLE on 2N team-corner rows with team-level conditional dispersion (~10-20)
        kap_tm_init = np.full(len(y_team), 20.0, dtype=float)
        beta = self._fit_beta(X_stack, off_stack, y_team, kap_tm_init)
        lam_tm = np.exp(np.clip(off_stack + X_stack @ beta, -4.0, 4.5))
        g_lk_tm, lk_map_tm = self._estimate_cond_kappas(leagues_stack, y_team, lam_tm, kappa_cap=50.0)

        kap_tm_vec = np.exp(np.array([lk_map_tm.get(lg, g_lk_tm) for lg in leagues_stack], dtype=float))
        beta = self._fit_beta(X_stack, off_stack, y_team, kap_tm_vec, beta0=beta)
        lam_tm = np.exp(np.clip(off_stack + X_stack @ beta, -4.0, 4.5))
        g_lk_tm, lk_map_tm = self._estimate_cond_kappas(leagues_stack, y_team, lam_tm, kappa_cap=50.0)

        # Stage 2: Fit total-match conditional dispersion on (y_total | lam_H + lam_A)
        # Absorbs Cov(HC, AC) < 0 directly without assuming independent convolution
        lam_h = np.exp(np.clip(off_h + X_h @ beta, -4.0, 4.5))
        lam_a = np.exp(np.clip(off_a + X_a @ beta, -4.0, 4.5))
        lam_tot = lam_h + lam_a
        y_tot = train_df[target_col].to_numpy(dtype=float)
        g_lk_tot, lk_map_tot = self._estimate_cond_kappas(leagues, y_tot, lam_tot, kappa_cap=self.kappa_cap)

        self.beta_ = beta
        self.global_team_cond_log_kappa_ = g_lk_tm
        self.team_cond_log_kappa_map_ = lk_map_tm
        self.global_cond_log_kappa_ = g_lk_tot
        self.cond_log_kappa_map_ = lk_map_tot
        self.alpha_ = np.array([g_lk_tot, 1.0])
        return self

    def predict_team_params(self, df):
        """Return calibrated (lam_H, lam_A, kap_team, kap_tot) arrays."""
        X_h, off_h, X_a, off_a = self._build_team_matrices(df)
        lam_h = np.exp(np.clip(off_h + X_h @ self.beta_, -4.0, 4.5))
        lam_a = np.exp(np.clip(off_a + X_a @ self.beta_, -4.0, 4.5))
        leagues = df["league"].to_numpy()
        log_k_tot = np.array([self.cond_log_kappa_map_.get(lg, self.global_cond_log_kappa_) for lg in leagues], dtype=float)
        kap_tot = np.exp(np.clip(log_k_tot, np.log(5.0), np.log(self.kappa_cap)))
        log_k_tm = np.array([self.team_cond_log_kappa_map_.get(lg, self.global_team_cond_log_kappa_) for lg in leagues], dtype=float)
        kap_tm = np.exp(np.clip(log_k_tm, np.log(3.0), np.log(50.0)))
        return lam_h, lam_a, kap_tm, kap_tot

    def predict_params(self, df):
        lam_h, lam_a, _, kap_tot = self.predict_team_params(df)
        lam_tot = lam_h + lam_a
        vmr = 1.0 + lam_tot / kap_tot
        return lam_tot, kap_tot, vmr

    @staticmethod
    def _single_leg_ou(lam: float, kap: float, leg_line: float) -> tuple[float, float, float]:
        p_scipy = kap / (lam + kap)
        if abs(leg_line - round(leg_line)) < 1e-6:
            c = int(round(leg_line))
            p_under = float(nbinom.cdf(c - 1, kap, p_scipy)) if c > 0 else 0.0
            p_push = float(nbinom.pmf(c, kap, p_scipy))
            p_over = max(0.0, float(1.0 - p_under - p_push))
            return p_over, p_under, p_push
        c_floor = int(np.floor(leg_line))
        p_under = float(nbinom.cdf(c_floor, kap, p_scipy))
        p_over = max(0.0, float(1.0 - p_under))
        return p_over, p_under, 0.0

    @classmethod
    def prob_ou(cls, lam: float, kap: float, corner_line: float) -> tuple[float, float, float]:
        """Return effective (p_over, p_under, p_push) for half, whole, or quarter (.25/.75) lines."""
        ln = float(corner_line)
        q = int(round(ln * 4.0))
        if abs(ln * 4.0 - q) < 1e-4 and (q % 2 != 0):
            c1 = (q - 1) / 4.0
            c2 = (q + 1) / 4.0
            po1, pu1, pp1 = cls._single_leg_ou(lam, kap, c1)
            po2, pu2, pp2 = cls._single_leg_ou(lam, kap, c2)
            return 0.5 * (po1 + po2), 0.5 * (pu1 + pu2), 0.5 * (pp1 + pp2)
        return cls._single_leg_ou(lam, kap, ln)

    @classmethod
    def fair_odds_for_line(cls, lam: float, kap: float, corner_line: float):
        p_over, p_under, p_push = cls.prob_ou(lam, kap, corner_line)
        non_push = max(1.0 - p_push, 1e-9)
        fair_over = non_push / p_over if p_over > 1e-9 else np.nan
        fair_under = non_push / p_under if p_under > 1e-9 else np.nan
        return p_over, p_under, p_push, fair_over, fair_under

    @classmethod
    def fair_odds_ladder(cls, lam: float, kap: float, lines=(8.5, 9.5, 10.5, 11.5)) -> pd.DataFrame:
        rows = []
        for ln in lines:
            po, pu, pp, fo, fu = cls.fair_odds_for_line(lam, kap, ln)
            rows.append({
                "Line": ln,
                "P(Over) %": round(po * 100.0, 1),
                "Fair Over": round(fo, 2) if pd.notna(fo) else np.nan,
                "P(Under) %": round(pu * 100.0, 1),
                "Fair Under": round(fu, 2) if pd.notna(fu) else np.nan,
            })
        return pd.DataFrame(rows)

    def predict_fixture(
        self,
        encoder,
        league,
        tg,
        sup,
        home_for,
        home_ag,
        away_for,
        away_ag,
        home_shots_for=None,
        home_shots_ag=None,
        away_shots_for=None,
        away_shots_ag=None,
        league_defaults=None,
    ) -> dict:
        fb = (league_defaults or {}).get(league, _DEFAULT_BASES)
        lg_hf = float(fb.get("home_for", _DEFAULT_BASES["home_for"]))
        lg_ha = float(fb.get("home_ag", _DEFAULT_BASES["home_ag"]))
        lg_af = float(fb.get("away_for", _DEFAULT_BASES["away_for"]))
        lg_aa = float(fb.get("away_ag", _DEFAULT_BASES["away_ag"]))
        lg_hsf = float(fb.get("home_shots_for", _DEFAULT_BASES["home_shots_for"]))
        lg_hsa = float(fb.get("home_shots_ag", _DEFAULT_BASES["home_shots_ag"]))
        lg_asf = float(fb.get("away_shots_for", _DEFAULT_BASES["away_shots_for"]))
        lg_asa = float(fb.get("away_shots_ag", _DEFAULT_BASES["away_shots_ag"]))

        row = encoder.transform(pd.DataFrame([{
            "league": league,
            "TG": float(tg),
            "SUP": float(sup),
            "home_for": float(home_for),
            "home_ag": float(home_ag),
            "away_for": float(away_for),
            "away_ag": float(away_ag),
            "home_shots_for": float(home_shots_for) if (home_shots_for is not None and np.isfinite(home_shots_for)) else lg_hsf,
            "home_shots_ag": float(home_shots_ag) if (home_shots_ag is not None and np.isfinite(home_shots_ag)) else lg_hsa,
            "away_shots_for": float(away_shots_for) if (away_shots_for is not None and np.isfinite(away_shots_for)) else lg_asf,
            "away_shots_ag": float(away_shots_ag) if (away_shots_ag is not None and np.isfinite(away_shots_ag)) else lg_asa,
            "lg_hf_base": lg_hf,
            "lg_ha_base": lg_ha,
            "lg_af_base": lg_af,
            "lg_aa_base": lg_aa,
            "lg_hsf_base": lg_hsf,
            "lg_hsa_base": lg_hsa,
            "lg_asf_base": lg_asf,
            "lg_asa_base": lg_asa,
        }]))
        lam_h, lam_a, kap_tm, kap_tot = self.predict_team_params(row)
        mu_h, mu_a = float(lam_h[0]), float(lam_a[0])
        mu_tot = mu_h + mu_a
        kap = float(kap_tot[0])
        vmr = 1.0 + mu_tot / kap

        return {
            "mu_total": mu_tot,
            "mu_home": mu_h,
            "mu_away": mu_a,
            "kappa": kap,
            "kappa_team": float(kap_tm[0]),
            "vmr": vmr,
            "TG": float(tg),
            "SUP": float(sup),
        }


# ============================================================
# 4. EV, Staking & Grading Helpers
# ============================================================

def calculate_ev(model_prob: float, decimal_odds: float, push_prob: float = 0.0) -> float:
    """Expected value % including push refund on whole lines."""
    loss_prob = max(0.0, 1.0 - model_prob - push_prob)
    ev = model_prob * (decimal_odds - 1.0) - loss_prob
    return ev * 100.0


def calculate_staking(
    model_prob: float,
    decimal_odds: float,
    ev_pct: float,
    push_prob: float = 0.0,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
    min_ev_threshold: float = 3.0,
) -> dict:
    """
    Calculate Even (Flat) Stake and Confidence-Weighted Stake.
    Returns PASS ($0.00) whenever EV% is below min_ev_threshold or <= 0.
    """
    is_play = (ev_pct >= min_ev_threshold) and (ev_pct > 0.0) and (decimal_odds > 1.0)
    b = max(decimal_odds - 1.0, 1e-6)
    p_loss = max(0.0, 1.0 - model_prob - push_prob)
    non_push = max(1.0 - push_prob, 1e-6)
    full_kelly = max(0.0, (model_prob * b - p_loss) / (b * non_push)) if is_play else 0.0
    q_kelly_pct = min(full_kelly * 0.25, 0.05)

    if not is_play:
        return {
            "is_play": False,
            "confidence_tier": "PASS",
            "kelly_pct": 0.0,
            "flat_stake": 0.0,
            "conf_stake": 0.0,
        }

    if ev_pct >= 10.0:
        tier, mult = "Max (2.0u)", 2.0
    elif ev_pct >= 7.0:
        tier, mult = "High (1.5u)", 1.5
    elif ev_pct >= 4.5:
        tier, mult = "Medium (1.0u)", 1.0
    else:
        tier, mult = "Low (0.5u)", 0.5

    flat_stake = round(float(flat_unit), 2)
    if sizing_mode == "Quarter-Kelly":
        conf_stake = round(max(flat_unit * 0.25, bankroll * q_kelly_pct), 2)
    else:
        conf_stake = round(flat_unit * mult, 2)

    return {
        "is_play": True,
        "confidence_tier": tier,
        "kelly_pct": round(q_kelly_pct * 100.0, 2),
        "flat_stake": flat_stake,
        "conf_stake": conf_stake,
    }


def grade_bet_outcome(
    bet_side: str,
    line: float,
    actual_total_corners: int,
    odds: float,
    flat_stake: float,
    conf_stake: float,
) -> dict:
    """Grade Win / Loss / Push (including half-win / half-loss on .25/.75 split lines) and compute P/L."""
    ln = float(line)
    q = int(round(ln * 4.0))
    if abs(ln * 4.0 - q) < 1e-4 and (q % 2 != 0):
        legs = ((q - 1) / 4.0, (q + 1) / 4.0)
    else:
        legs = (ln,)

    def _leg_pnl_mult(leg_ln: float) -> float:
        if bet_side == "Over":
            if actual_total_corners > leg_ln:
                return float(odds) - 1.0
            if actual_total_corners < leg_ln:
                return -1.0
            return 0.0
        if actual_total_corners < leg_ln:
            return float(odds) - 1.0
        if actual_total_corners > leg_ln:
            return -1.0
        return 0.0

    net_mult = sum(_leg_pnl_mult(c) for c in legs) / float(len(legs))
    if net_mult > 1e-9:
        status = "Win"
    elif net_mult < -1e-9:
        status = "Loss"
    else:
        status = "Push"

    flat_pnl = round(flat_stake * net_mult, 2) if (flat_stake and status != "Push") else 0.0
    conf_pnl = round(conf_stake * net_mult, 2) if (conf_stake and status != "Push") else 0.0

    return {"status": status, "flat_pnl": flat_pnl, "conf_pnl": conf_pnl}


# ============================================================
# 5. Historical Data Loading, Venue Features & Training Pipeline
# ============================================================

def _pick_first_col(df, candidates):
    present = [c for c in candidates if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index, dtype=float)
    block = df[present].apply(pd.to_numeric, errors="coerce")
    return block.bfill(axis=1).iloc[:, 0]


def _parse_fd_raw(content: bytes, league: str) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(content), encoding="latin-1", on_bad_lines="skip")
    if not {"Date", "HomeTeam", "AwayTeam", "HC", "AC"}.issubset(raw.columns):
        return pd.DataFrame()

    def num_col(col_name):
        return pd.to_numeric(raw[col_name], errors="coerce") if col_name in raw.columns else np.nan

    out = pd.DataFrame({
        "Date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed", errors="coerce"),
        "league": league,
        "HomeTeam": raw["HomeTeam"].astype(str).str.strip(),
        "AwayTeam": raw["AwayTeam"].astype(str).str.strip(),
        "HC": num_col("HC"),
        "AC": num_col("AC"),
        "FTHG": num_col("FTHG"),
        "FTAG": num_col("FTAG"),
        "HTHG": num_col("HTHG"),
        "HTAG": num_col("HTAG"),
        "HS": num_col("HS"),
        "AS": num_col("AS"),
        "HST": num_col("HST"),
        "AST": num_col("AST"),
        "HR": num_col("HR"),
        "AR": num_col("AR"),
        "odds_h": _pick_first_col(raw, ["PSH", "AvgH", "B365H"]),
        "odds_d": _pick_first_col(raw, ["PSD", "AvgD", "B365D"]),
        "odds_a": _pick_first_col(raw, ["PSA", "AvgA", "B365A"]),
        "odds_o": _pick_first_col(raw, ["P>2.5", "Avg>2.5", "B365>2.5"]),
        "odds_u": _pick_first_col(raw, ["P<2.5", "Avg<2.5", "B365<2.5"]),
    })
    out = out.dropna(subset=["Date", "HomeTeam", "AwayTeam", "HC", "AC"]).copy()
    out["total_corners"] = out["HC"] + out["AC"]
    return out


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_all_football_data(seasons=DEFAULT_SEASONS) -> tuple[pd.DataFrame, list[str]]:
    """Fetch Big Five league corner, goal, shot, card & odds CSVs from football-data.co.uk."""
    frames = []
    notes = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for league, cfg in LEAGUE_CONFIG.items():
        code = cfg["fd_code"]
        loaded = 0
        for season in seasons:
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            try:
                resp = requests.get(url, headers=headers, timeout=12)
                if resp.status_code != 200 or len(resp.content) < 200:
                    continue
                out = _parse_fd_raw(resp.content, league)
                if out.empty:
                    continue
                odds_cols = ["odds_h", "odds_d", "odds_a", "odds_o", "odds_u"]
                out = out.dropna(subset=odds_cols)
                out = out[(out[odds_cols] > 1.0).all(axis=1)]
                frames.append(out)
                loaded += len(out)
            except Exception as exc:
                notes.append(f"{league} {season}: {type(exc).__name__}")
        notes.append(f"{league}: {loaded} matches")

    if not frames:
        return pd.DataFrame(), notes

    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["Date", "league", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)
    return combined, notes


def fetch_latest_results_fresh(league_name: str, seasons=("2627", "2526")) -> pd.DataFrame:
    """Uncached fresh fetch specifically for the Check & Auto-Settle button."""
    if league_name not in LEAGUE_CONFIG:
        return pd.DataFrame()
    code = LEAGUE_CONFIG[league_name]["fd_code"]
    headers = {"User-Agent": "Mozilla/5.0"}
    dfs = []
    for season in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200 or len(resp.content) < 200:
                continue
            df = _parse_fd_raw(resp.content, league_name)
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).sort_values(
        ["Date", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)


def _compute_causal_league_venue_baselines(
    long_df: pd.DataFrame,
    half_life_days: float = 120.0,
    prior_weight: float = 25.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Compute strictly-prior (< Date) exponentially time-decayed league-venue baselines
    matching the 120d-HL league offset horizon, plus live post-latest-match baselines
    for `league_defaults`. Prevents multi-year regime drift from contaminating team log-ratios.
    """
    stat_specs = [
        ("c_for", "lg_c_for_base", {"H": 5.4, "A": 4.4}),
        ("c_ag", "lg_c_ag_base", {"H": 4.4, "A": 5.4}),
        ("s_for", "lg_s_for_base", {"H": 13.8, "A": 11.2}),
        ("s_ag", "lg_s_ag_base", {"H": 11.2, "A": 13.8}),
    ]
    out_df = long_df.copy()
    for _, out_col, _ in stat_specs:
        out_df[out_col] = np.nan

    global_max_day = (
        int(out_df["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64).max())
        if not out_df.empty
        else 0
    )
    live_bases: dict[tuple[str, str], dict[str, float]] = {}

    for (lg, side), grp in out_df.groupby(["league", "side"], sort=False):
        idx = grp.index.to_numpy()
        days = grp["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
        n_g = len(days)
        live_rec: dict[str, float] = {}

        for raw_col, out_col, priors in stat_specs:
            mu0 = float(priors[side])
            vals = pd.to_numeric(grp[raw_col], errors="coerce").to_numpy(dtype=float)
            col_out = np.empty(n_g, dtype=float)
            w_num = 0.0
            w_den = 0.0
            prev_day = None
            i = 0
            while i < n_g:
                cur_day = days[i]
                j = i + 1
                while j < n_g and days[j] == cur_day:
                    j += 1
                if prev_day is not None:
                    delta = max(0, int(cur_day - prev_day))
                    decay = 0.5 ** (delta / float(half_life_days))
                    w_num *= decay
                    w_den *= decay
                # Strictly prior (< cur_day) decayed baseline for all matches on cur_day
                col_out[i:j] = (w_num + prior_weight * mu0) / (w_den + prior_weight)

                chunk = vals[i:j]
                valid = np.isfinite(chunk)
                if valid.any():
                    w_num += float(chunk[valid].sum())
                    w_den += float(valid.sum())
                prev_day = cur_day
                i = j

            out_df.loc[idx, out_col] = col_out

            if prev_day is not None:
                tail_delta = max(0, int(global_max_day - prev_day))
                tail_decay = 0.5 ** (tail_delta / float(half_life_days))
                live_val = (w_num * tail_decay + prior_weight * mu0) / (w_den * tail_decay + prior_weight)
            else:
                live_val = mu0
            live_rec[raw_col] = float(live_val)

        live_bases[(lg, side)] = live_rec

    return out_df, live_bases


def _fit_score_state_gamma(df_slice: pd.DataFrame) -> float:
    """
    Fit one global score-state neutralization scalar `gamma` strictly on a historical training slice.
    Measures how unexpected score differential (0.6*HT_diff + 0.4*FT_diff - SUP) inflates/deflates team corners.
    Negative gamma means trailing unexpectedly inflates corners (so exp(-gamma * dg) neutralizes past matches).
    """
    if df_slice.empty or not {"HC", "AC", "lg_hf_base", "lg_af_base", "SUP"}.issubset(df_slice.columns):
        return 0.0
    xs, ys = [], []
    for row in df_slice.itertuples(index=False):
        fthg = getattr(row, "FTHG", np.nan)
        ftag = getattr(row, "FTAG", np.nan)
        hthg = getattr(row, "HTHG", np.nan)
        htag = getattr(row, "HTAG", np.nan)
        ft_d = (float(fthg) - float(ftag)) if (np.isfinite(fthg) and np.isfinite(ftag)) else 0.0
        ht_d = (float(hthg) - float(htag)) if (np.isfinite(hthg) and np.isfinite(htag)) else ft_d
        g_h = float(np.clip(0.6 * ht_d + 0.4 * ft_d, -2.0, 2.0))
        sup_v = float(getattr(row, "SUP", 0.0))
        if not np.isfinite(sup_v):
            sup_v = 0.0
        dg_h = g_h - float(np.clip(sup_v, -2.0, 2.0))
        if row.HC > 0 and row.lg_hf_base > 0:
            xs.append(dg_h)
            ys.append(math.log(float(row.HC) / float(row.lg_hf_base)))
        if row.AC > 0 and row.lg_af_base > 0:
            xs.append(-dg_h)
            ys.append(math.log(float(row.AC) / float(row.lg_af_base)))
    if len(xs) < 100:
        return 0.0
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    xc = xa - xa.mean()
    yc = ya - ya.mean()
    gamma = float(np.sum(xc * yc) / max(float(np.sum(xc ** 2)), 1e-9))
    return float(np.clip(gamma, -0.15, 0.0))


def add_rolling_team_features(
    df,
    window=10,
    venue_window=8,
    ewm_halflife_ov=14.0,
    ewm_halflife_v=10.0,
    venue_shrink=4.0,
    eb_corner_shrink=5.0,
    eb_shot_shrink=4.0,
    lg_base_hl_days=120.0,
    use_red_downweight=False,
    w_red_asym=0.35,
    w_red_both=0.50,
    gamma_score=0.0,
    use_opp_adj=True,
    opp_clip=(0.80, 1.25),
    min_prior=3,
):
    """
    Strictly causal day-by-day chronological EWMA builder with:
      1. Time-matched 120d-HL strictly-prior (< Date) league-venue baselines.
      2. Score-state neutralization (global gamma fitted strictly on prior training slice; opposite sign for c_for vs c_ag).
      3. Exposure-weighted opponent schedule adjustment: EWMA(c) / EWMA(lg_base * clip(r_opp_prior, 0.80, 1.25))
         — strictly causal (< Date) and free of Jensen's inequality inflation.
      (Optional `use_red_downweight` defaults to False after ablation showed un-timestamped HR/AR hurts all splits.)
    """
    work = df.sort_values(
        ["Date", "league", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True).copy()
    work["match_idx"] = np.arange(len(work))

    home_app = work[["match_idx", "Date", "league", "HomeTeam", "HC", "AC", "HS", "AS", "HST", "HTHG", "HTAG", "FTHG"]].rename(
        columns={"HomeTeam": "team", "HC": "c_for", "AC": "c_ag", "HS": "s_for", "AS": "s_ag", "HST": "sot_for", "FTHG": "g_for"}
    )
    home_app["side"] = "H"

    away_app = work[["match_idx", "Date", "league", "AwayTeam", "AC", "HC", "AS", "HS", "AST", "HTHG", "HTAG", "FTAG"]].rename(
        columns={"AwayTeam": "team", "AC": "c_for", "HC": "c_ag", "AS": "s_for", "HS": "s_ag", "AST": "sot_for", "FTAG": "g_for"}
    )
    away_app["side"] = "A"

    long_df = pd.concat([home_app, away_app], ignore_index=True)
    long_df = long_df.sort_values(["Date", "match_idx"], kind="mergesort").reset_index(drop=True)

    # 1) Time-matched 120d-HL strictly prior (< Date) league-venue baselines
    long_df, live_bases = _compute_causal_league_venue_baselines(
        long_df, half_life_days=lg_base_hl_days, prior_weight=25.0
    )

    h_base_df = long_df[long_df["side"] == "H"][[
        "match_idx", "lg_c_for_base", "lg_c_ag_base", "lg_s_for_base", "lg_s_ag_base"
    ]].rename(columns={
        "lg_c_for_base": "lg_hf_base",
        "lg_c_ag_base": "lg_ha_base",
        "lg_s_for_base": "lg_hsf_base",
        "lg_s_ag_base": "lg_hsa_base",
    })
    a_base_df = long_df[long_df["side"] == "A"][[
        "match_idx", "lg_c_for_base", "lg_c_ag_base", "lg_s_for_base", "lg_s_ag_base"
    ]].rename(columns={
        "lg_c_for_base": "lg_af_base",
        "lg_c_ag_base": "lg_aa_base",
        "lg_s_for_base": "lg_asf_base",
        "lg_s_ag_base": "lg_asa_base",
    })
    work = work.merge(h_base_df, on="match_idx", how="left").merge(a_base_df, on="match_idx", how="left")

    # 2) Strictly causal day-by-day chronological EWMA loop (red-card + score-state + opponent exposure)
    n = len(work)
    days = work["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    dec_ov = 0.5 ** (1.0 / float(ewm_halflife_ov))
    dec_v = 0.5 ** (1.0 / float(ewm_halflife_v))

    ov_st: dict[tuple[str, str], dict[str, list[float]]] = {}
    ov_cnt: dict[tuple[str, str], int] = {}
    v_st: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    v_cnt: dict[tuple[str, str, str], int] = {}

    def _get_ratio(lg: str, tm: str, side: str, stat: str, k_eb: float) -> float:
        n_tot = float(min(ov_cnt.get((lg, tm), 0), 25))
        n_v = float(min(v_cnt.get((lg, tm, side), 0), 20))
        ov_pair = ov_st.get((lg, tm), {}).get(stat)
        v_pair = v_st.get((lg, tm, side), {}).get(stat)
        if not ov_pair or ov_pair[1] <= 0.0:
            return 1.0
        r_ov = ov_pair[0] / max(ov_pair[1], 1e-6)
        r_v = (v_pair[0] / max(v_pair[1], 1e-6)) if (v_pair and v_pair[1] > 0.0) else r_ov
        r_raw = (n_v * r_v + venue_shrink * r_ov) / (n_v + venue_shrink)
        return (n_tot * r_raw + k_eb * 1.0) / (n_tot + k_eb)

    def _upd_pair(store, key, stat: str, val: float, exp_base: float, dec_base: float, w_obs: float):
        if not np.isfinite(val) or not np.isfinite(exp_base) or exp_base <= 0.0:
            return
        d = store.setdefault(key, {})
        pair = d.get(stat)
        if pair is None:
            d[stat] = [w_obs * val, w_obs * exp_base]
        elif w_obs >= 0.9999:
            pair[0] = dec_base * pair[0] + val
            pair[1] = dec_base * pair[1] + exp_base
        else:
            eff_dec = 1.0 - w_obs * (1.0 - dec_base)
            pair[0] = eff_dec * pair[0] + w_obs * val
            pair[1] = eff_dec * pair[1] + w_obs * exp_base

    out_hf = np.empty(n, dtype=float)
    out_ha = np.empty(n, dtype=float)
    out_af = np.empty(n, dtype=float)
    out_aa = np.empty(n, dtype=float)
    out_hsf = np.empty(n, dtype=float)
    out_hsa = np.empty(n, dtype=float)
    out_asf = np.empty(n, dtype=float)
    out_asa = np.empty(n, dtype=float)
    out_hp = np.empty(n, dtype=int)
    out_ap = np.empty(n, dtype=int)

    lg_arr = work["league"].to_numpy()
    ht_arr = work["HomeTeam"].to_numpy()
    at_arr = work["AwayTeam"].to_numpy()
    hc_arr = work["HC"].to_numpy(dtype=float)
    ac_arr = work["AC"].to_numpy(dtype=float)
    hs_arr = pd.to_numeric(work["HS"], errors="coerce").to_numpy(dtype=float) if "HS" in work.columns else np.full(n, np.nan)
    as_arr = pd.to_numeric(work["AS"], errors="coerce").to_numpy(dtype=float) if "AS" in work.columns else np.full(n, np.nan)
    hr_arr = pd.to_numeric(work["HR"], errors="coerce").to_numpy(dtype=float) if "HR" in work.columns else np.zeros(n)
    ar_arr = pd.to_numeric(work["AR"], errors="coerce").to_numpy(dtype=float) if "AR" in work.columns else np.zeros(n)
    hthg_arr = pd.to_numeric(work["HTHG"], errors="coerce").to_numpy(dtype=float) if "HTHG" in work.columns else np.full(n, np.nan)
    htag_arr = pd.to_numeric(work["HTAG"], errors="coerce").to_numpy(dtype=float) if "HTAG" in work.columns else np.full(n, np.nan)
    fthg_arr = pd.to_numeric(work["FTHG"], errors="coerce").to_numpy(dtype=float) if "FTHG" in work.columns else np.full(n, np.nan)
    ftag_arr = pd.to_numeric(work["FTAG"], errors="coerce").to_numpy(dtype=float) if "FTAG" in work.columns else np.full(n, np.nan)
    sup_arr = pd.to_numeric(work["SUP"], errors="coerce").to_numpy(dtype=float) if "SUP" in work.columns else np.zeros(n)

    l_hf = work["lg_hf_base"].to_numpy(dtype=float)
    l_ha = work["lg_ha_base"].to_numpy(dtype=float)
    l_af = work["lg_af_base"].to_numpy(dtype=float)
    l_aa = work["lg_aa_base"].to_numpy(dtype=float)
    l_hsf = work["lg_hsf_base"].to_numpy(dtype=float)
    l_hsa = work["lg_hsa_base"].to_numpy(dtype=float)
    l_asf = work["lg_asf_base"].to_numpy(dtype=float)
    l_asa = work["lg_asa_base"].to_numpy(dtype=float)

    lo_opp, hi_opp = float(opp_clip[0]), float(opp_clip[1])
    i = 0
    while i < n:
        cur_day = days[i]
        j = i + 1
        while j < n and days[j] == cur_day:
            j += 1

        # Pass A: read strictly prior (< cur_day) team profiles for all matches on cur_day
        day_priors = []
        for k in range(i, j):
            lg, ht, at = str(lg_arr[k]), str(ht_arr[k]), str(at_arr[k])
            rhf = _get_ratio(lg, ht, "H", "c_for", eb_corner_shrink)
            rha = _get_ratio(lg, ht, "H", "c_ag", eb_corner_shrink)
            raf = _get_ratio(lg, at, "A", "c_for", eb_corner_shrink)
            raa = _get_ratio(lg, at, "A", "c_ag", eb_corner_shrink)
            rhsf = _get_ratio(lg, ht, "H", "s_for", eb_shot_shrink)
            rhsa = _get_ratio(lg, ht, "H", "s_ag", eb_shot_shrink)
            rasf = _get_ratio(lg, at, "A", "s_for", eb_shot_shrink)
            rasa = _get_ratio(lg, at, "A", "s_ag", eb_shot_shrink)

            out_hf[k] = l_hf[k] * rhf
            out_ha[k] = l_ha[k] * rha
            out_af[k] = l_af[k] * raf
            out_aa[k] = l_aa[k] * raa
            out_hsf[k] = l_hsf[k] * rhsf
            out_hsa[k] = l_hsa[k] * rhsa
            out_asf[k] = l_asf[k] * rasf
            out_asa[k] = l_asa[k] * rasa
            out_hp[k] = ov_cnt.get((lg, ht), 0)
            out_ap[k] = ov_cnt.get((lg, at), 0)
            day_priors.append((k, lg, ht, at, rhf, rha, raf, raa, rhsf, rhsa, rasf, rasa))

        # Pass B: update team EWMA states with cur_day's completed matches
        for (k, lg, ht, at, rhf, rha, raf, raa, rhsf, rhsa, rasf, rasa) in day_priors:
            w_obs = 1.0
            if use_red_downweight:
                hr = hr_arr[k] if np.isfinite(hr_arr[k]) else 0.0
                ar = ar_arr[k] if np.isfinite(ar_arr[k]) else 0.0
                if (hr + ar) > 0:
                    w_obs = float(w_red_asym) if (hr != ar) else float(w_red_both)

            hc_obs = hc_arr[k]
            ac_obs = ac_arr[k]
            if abs(float(gamma_score)) > 1e-9:
                ft_d = (fthg_arr[k] - ftag_arr[k]) if (np.isfinite(fthg_arr[k]) and np.isfinite(ftag_arr[k])) else 0.0
                ht_d = (hthg_arr[k] - htag_arr[k]) if (np.isfinite(hthg_arr[k]) and np.isfinite(htag_arr[k])) else ft_d
                g_h = float(np.clip(0.6 * ht_d + 0.4 * ft_d, -2.0, 2.0))
                sup_k = sup_arr[k] if np.isfinite(sup_arr[k]) else 0.0
                dg_h = g_h - float(np.clip(sup_k, -2.0, 2.0))
                hc_obs = hc_obs * math.exp(-float(gamma_score) * dg_h)
                ac_obs = ac_obs * math.exp(+float(gamma_score) * dg_h)

            if use_opp_adj:
                m_hc = min(hi_opp, max(lo_opp, raa))
                m_ac = min(hi_opp, max(lo_opp, rha))
                m_h_ag = min(hi_opp, max(lo_opp, raf))
                m_a_ag = min(hi_opp, max(lo_opp, rhf))
                m_hs = min(hi_opp, max(lo_opp, rasa))
                m_as = min(hi_opp, max(lo_opp, rhsa))
                m_hs_ag = min(hi_opp, max(lo_opp, rasf))
                m_as_ag = min(hi_opp, max(lo_opp, rhsf))
            else:
                m_hc = m_ac = m_h_ag = m_a_ag = m_hs = m_as = m_hs_ag = m_as_ag = 1.0

            for store, key, dec_b in ((ov_st, (lg, ht), dec_ov), (v_st, (lg, ht, "H"), dec_v)):
                _upd_pair(store, key, "c_for", hc_obs, l_hf[k] * m_hc, dec_b, w_obs)
                _upd_pair(store, key, "c_ag", ac_obs, l_ha[k] * m_h_ag, dec_b, w_obs)
                _upd_pair(store, key, "s_for", hs_arr[k], l_hsf[k] * m_hs, dec_b, w_obs)
                _upd_pair(store, key, "s_ag", as_arr[k], l_hsa[k] * m_hs_ag, dec_b, w_obs)
            ov_cnt[(lg, ht)] = ov_cnt.get((lg, ht), 0) + 1
            v_cnt[(lg, ht, "H")] = v_cnt.get((lg, ht, "H"), 0) + 1

            for store, key, dec_b in ((ov_st, (lg, at), dec_ov), (v_st, (lg, at, "A"), dec_v)):
                _upd_pair(store, key, "c_for", ac_obs, l_af[k] * m_ac, dec_b, w_obs)
                _upd_pair(store, key, "c_ag", hc_obs, l_aa[k] * m_a_ag, dec_b, w_obs)
                _upd_pair(store, key, "s_for", as_arr[k], l_asf[k] * m_as, dec_b, w_obs)
                _upd_pair(store, key, "s_ag", hs_arr[k], l_asa[k] * m_as_ag, dec_b, w_obs)
            ov_cnt[(lg, at)] = ov_cnt.get((lg, at), 0) + 1
            v_cnt[(lg, at, "A")] = v_cnt.get((lg, at, "A"), 0) + 1

        i = j

    work["home_for"] = out_hf
    work["home_ag"] = out_ha
    work["away_for"] = out_af
    work["away_ag"] = out_aa
    work["home_shots_for"] = out_hsf
    work["home_shots_ag"] = out_hsa
    work["away_shots_for"] = out_asf
    work["away_shots_ag"] = out_asa
    work["home_prior"] = out_hp
    work["away_prior"] = out_ap

    # 3) Read live team_stats directly from final chronological EWMA state (100% identical train-vs-serve math)
    team_stats = {}
    league_defaults = {}
    for lg, lg_grp in long_df.groupby("league"):
        hb = live_bases.get((lg, "H"), {})
        ab = live_bases.get((lg, "A"), {})
        lg_hf = float(hb.get("c_for", 5.4))
        lg_ha = float(hb.get("c_ag", 4.4))
        lg_af = float(ab.get("c_for", 4.4))
        lg_aa = float(ab.get("c_ag", 5.4))
        lg_hsf = float(hb.get("s_for", 13.8))
        lg_hsa = float(hb.get("s_ag", 11.2))
        lg_asf = float(ab.get("s_for", 11.2))
        lg_asa = float(ab.get("s_ag", 13.8))

        league_defaults[lg] = {
            "home_for": round(lg_hf, 4),
            "home_ag": round(lg_ha, 4),
            "away_for": round(lg_af, 4),
            "away_ag": round(lg_aa, 4),
            "home_shots_for": round(lg_hsf, 4),
            "home_shots_ag": round(lg_hsa, 4),
            "away_shots_for": round(lg_asf, 4),
            "away_shots_ag": round(lg_asa, 4),
        }

        lg_dict = {}
        for tm, tgrp in lg_grp.groupby("team"):
            hf = lg_hf * _get_ratio(str(lg), str(tm), "H", "c_for", eb_corner_shrink)
            ha = lg_ha * _get_ratio(str(lg), str(tm), "H", "c_ag", eb_corner_shrink)
            af = lg_af * _get_ratio(str(lg), str(tm), "A", "c_for", eb_corner_shrink)
            aa = lg_aa * _get_ratio(str(lg), str(tm), "A", "c_ag", eb_corner_shrink)
            hsf = lg_hsf * _get_ratio(str(lg), str(tm), "H", "s_for", eb_shot_shrink)
            hsa = lg_hsa * _get_ratio(str(lg), str(tm), "H", "s_ag", eb_shot_shrink)
            asf = lg_asf * _get_ratio(str(lg), str(tm), "A", "s_for", eb_shot_shrink)
            asa = lg_asa * _get_ratio(str(lg), str(tm), "A", "s_ag", eb_shot_shrink)

            tail_all = tgrp.tail(window)
            s_for = tail_all["s_for"].to_numpy(dtype=float)
            sot_for = tail_all["sot_for"].to_numpy(dtype=float)
            off_blk = s_for - sot_for
            ht_valid = tail_all["HTHG"].notna() & tail_all["HTAG"].notna()
            ht_00_rate = float(((tail_all.loc[ht_valid, "HTHG"] == 0) & (tail_all.loc[ht_valid, "HTAG"] == 0)).mean()) if ht_valid.any() else np.nan
            g_valid = tail_all["g_for"].notna()
            no_g_rate = float((tail_all.loc[g_valid, "g_for"] == 0).mean()) if g_valid.any() else np.nan

            lg_dict[tm] = {
                "home_for": round(hf, 4),
                "home_ag": round(ha, 4),
                "away_for": round(af, 4),
                "away_ag": round(aa, 4),
                "home_shots_for": round(hsf, 4),
                "home_shots_ag": round(hsa, 4),
                "away_shots_for": round(asf, 4),
                "away_shots_ag": round(asa, 4),
                "avg_corners_for": round(float(tail_all["c_for"].mean()), 2),
                "avg_corners_ag": round(float(tail_all["c_ag"].mean()), 2),
                "avg_shots_for": round(float(np.nanmean(s_for)), 1) if not np.all(np.isnan(s_for)) else np.nan,
                "avg_blocked_off_shots": round(float(np.nanmean(off_blk)), 1) if not np.all(np.isnan(off_blk)) else np.nan,
                "ht_0_0_rate": ht_00_rate,
                "no_goal_rate": no_g_rate,
                "games": int(len(tgrp)),
            }
        team_stats[lg] = lg_dict

    filtered = work[(work["home_prior"] >= min_prior) & (work["away_prior"] >= min_prior)].copy()
    filtered = filtered.reset_index(drop=True)
    filtered["match_idx"] = np.arange(len(filtered))
    return filtered, team_stats, league_defaults


def get_team_venue_stats(team_stats, league_defaults, league, team, side="H"):
    """Return (corners_for, corners_conceded, matched_bool, canonical_name)."""
    lg_map = team_stats.get(league, {})
    canonical, matched = normalize_team_name(team, lg_map.keys())
    if matched and canonical in lg_map:
        st_rec = lg_map[canonical]
        if side == "H":
            return st_rec["home_for"], st_rec["home_ag"], True, canonical
        return st_rec["away_for"], st_rec["away_ag"], True, canonical

    fb = league_defaults.get(league, _DEFAULT_BASES)
    if side == "H":
        return fb["home_for"], fb["home_ag"], False, canonical
    return fb["away_for"], fb["away_ag"], False, canonical


def get_team_venue_shots(team_stats, league_defaults, league, team, side="H"):
    """Return (shots_for, shots_conceded) EB-shrunk EWMA venue averages."""
    lg_map = team_stats.get(league, {})
    canonical, matched = normalize_team_name(team, lg_map.keys())
    if matched and canonical in lg_map:
        st_rec = lg_map[canonical]
        if side == "H":
            return st_rec.get("home_shots_for"), st_rec.get("home_shots_ag")
        return st_rec.get("away_shots_for"), st_rec.get("away_shots_ag")

    fb = league_defaults.get(league, _DEFAULT_BASES)
    if side == "H":
        return fb.get("home_shots_for", 13.8), fb.get("home_shots_ag", 11.2)
    return fb.get("away_shots_for", 11.2), fb.get("away_shots_ag", 13.8)


CORNER_STAT_LINES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5)


def _roc_auc_score(y_true, y_score) -> float:
    """Rank-based ROC-AUC without external sklearn dependency."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    u_stat = ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u_stat / (len(pos) * len(neg)))


def _fmt_wn(wins: int, total: int) -> str:
    if total <= 0:
        return "0/0 (—)"
    return f"{wins}/{total} ({wins / total * 100.0:.1f}%)"


def _fmt_wn_be(wins: int, total: int) -> str:
    if total <= 0:
        return "0/0 (—)"
    pct = wins / total * 100.0
    be_str = f"{total / wins:.2f}" if wins > 0 else "—"
    return f"{wins}/{total} ({pct:.1f}% | BE {be_str})"


def _sim_roi_pct(model_wins: int, model_total: int, raw_pct_frac: float, vig_margin: float) -> float:
    if model_total <= 0 or not np.isfinite(raw_pct_frac) or raw_pct_frac <= 0.0:
        return np.nan
    synth_odds = max(1.01, 1.0 / max(raw_pct_frac * (1.0 + vig_margin), 1e-6))
    return ((model_wins / model_total) * synth_odds - 1.0) * 100.0


def _fmt_wn_roi(wins: int, total: int, raw_pct_frac: float, vig_margin: float) -> str:
    if total <= 0:
        return "0/0 (—)"
    pct = wins / total * 100.0
    roi = _sim_roi_pct(wins, total, raw_pct_frac, vig_margin)
    if np.isfinite(roi):
        return f"{wins}/{total} ({pct:.1f}% | Sim {roi:+.1f}%)"
    return f"{wins}/{total} ({pct:.1f}%)"


def _compute_causal_league_encoding(
    feat_df: pd.DataFrame,
    m_mean: float = 35.0,
    m_shape: float = 100.0,
    rolling_days: int = 730,
    half_life_days: float | None = 120.0,
) -> pd.DataFrame:
    """
    Leak-free causal weekly league target encoding for Validation & Production models.
    Every match in week W is encoded strictly from prior matches (< week_start Monday 00:00),
    using an exponentially time-decayed rolling 2-season window.
    """
    sort_cols = ["Date", "match_idx"] if "match_idx" in feat_df.columns else ["Date", "league", "HomeTeam", "AwayTeam"]
    work = feat_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True).copy()
    week_starts = work["Date"].dt.normalize() - pd.to_timedelta(work["Date"].dt.weekday, unit="D")
    enc_mean = np.full(len(work), np.nan, dtype=float)
    enc_shape = np.full(len(work), np.nan, dtype=float)

    fallback_mean = float(np.log(max(work["total_corners"].iloc[: min(100, len(work))].mean(), 1e-3)))
    fallback_shape = float(np.log(50.0))

    for wk_start in week_starts.unique():
        mask_w = (week_starts == wk_start).to_numpy()
        cutoff_start = wk_start - pd.Timedelta(days=rolling_days)

        prior = work[work["Date"] < wk_start]
        if len(prior) < 30:
            enc_mean[mask_w] = fallback_mean
            enc_shape[mask_w] = fallback_shape
            continue

        recent_prior = prior[prior["Date"] >= cutoff_start]
        src = recent_prior if len(recent_prior) >= 200 else prior

        enc_w = LeagueTargetEncoder(m_mean=m_mean, m_shape=m_shape).fit(
            src, half_life_days=half_life_days, ref_date=wk_start, compute_shape=False
        )
        lg_slice = work.loc[mask_w, "league"]
        enc_mean[mask_w] = lg_slice.map(enc_w.mean_map_).fillna(enc_w.global_log_mean_).to_numpy(dtype=float)
        enc_shape[mask_w] = fallback_shape

    work["enc_league_mean"] = enc_mean
    work["enc_league_shape"] = enc_shape
    return work


def _evaluate_split(
    model: PolyUNegBinCornerModel,
    enc_df: pd.DataFrame,
    split_name: str,
    lines=(8.5, 9.5, 10.5, 11.5),
):
    """Score a Train or Holdout split across MAE, Bias, RMSE, AUC, and multi-line Brier/LogLoss."""
    lam_h, lam_a, kap_tm, kap = model.predict_team_params(enc_df)
    lam = lam_h + lam_a
    y = enc_df["total_corners"].to_numpy(dtype=float)
    base_mu = np.exp(enc_df["enc_league_mean"].to_numpy(dtype=float))

    err = lam - y
    mae = float(np.mean(np.abs(err)))
    base_mae = float(np.mean(np.abs(base_mu - y)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    pred_df = pd.DataFrame({
        "split": split_name,
        "date": enc_df["Date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "league": enc_df["league"].to_numpy(),
        "home": enc_df["HomeTeam"].to_numpy(),
        "away": enc_df["AwayTeam"].to_numpy(),
        "actual_home_corners": enc_df["HC"].to_numpy(dtype=int) if "HC" in enc_df.columns else np.nan,
        "actual_away_corners": enc_df["AC"].to_numpy(dtype=int) if "AC" in enc_df.columns else np.nan,
        "actual_corners": y.astype(int),
        "pred_mu_home": np.round(lam_h, 3),
        "pred_mu_away": np.round(lam_a, 3),
        "pred_lambda": np.round(lam, 3),
        "pred_kappa_team": np.round(kap_tm, 2),
        "pred_kappa": np.round(kap, 2),
        "tg": np.round(enc_df["TG"].to_numpy(dtype=float), 3) if "TG" in enc_df.columns else np.nan,
        "sup": np.round(enc_df["SUP"].to_numpy(dtype=float), 3) if "SUP" in enc_df.columns else np.nan,
        "base_league_mu": np.round(base_mu, 3),
        "error": np.round(err, 3),
    })

    p_scipy = kap / (lam + kap)
    all_probs = {}
    for ln in CORNER_STAT_LINES:
        c_floor = int(np.floor(ln))
        p_ov = np.clip(1.0 - nbinom.cdf(c_floor, kap, p_scipy), 1e-6, 1.0 - 1e-6)
        all_probs[ln] = p_ov
        pred_df[f"p_over_{str(ln).replace('.', '_')}"] = np.round(p_ov, 4)

    line_rows = []
    brier_95 = np.nan
    logloss_95 = np.nan
    auc_95 = np.nan
    for ln in lines:
        y_over = (y > ln).astype(float)
        p_over = all_probs[ln]
        rate = float(y_over.mean())
        brier = float(np.mean((y_over - p_over) ** 2))
        brier_naive = rate * (1.0 - rate)
        ll = float(-np.mean(y_over * np.log(p_over) + (1.0 - y_over) * np.log(1.0 - p_over)))
        ll_naive = float(-(rate * np.log(max(rate, 1e-6)) + (1.0 - rate) * np.log(max(1.0 - rate, 1e-6))))
        auc_v = _roc_auc_score(y_over, p_over)
        if abs(ln - 9.5) < 1e-6:
            brier_95, logloss_95, auc_95 = brier, ll, auc_v
        line_rows.append({
            "Split": split_name,
            "Line": ln,
            "Actual Over %": round(rate * 100.0, 1),
            "Avg Pred Over %": round(float(p_over.mean()) * 100.0, 1),
            "Gap %": round((rate - float(p_over.mean())) * 100.0, 1),
            "Brier Score": round(brier, 4),
            "Naive Brier": round(brier_naive, 4),
            "Log Loss": round(ll, 4),
            "Naive Log Loss": round(ll_naive, 4),
            "ROC-AUC": round(auc_v, 4) if pd.notna(auc_v) else np.nan,
        })

    summary = {
        "Split": split_name,
        "Matches": len(y),
        "Date Range": f"{enc_df['Date'].min().strftime('%Y-%m-%d')} → {enc_df['Date'].max().strftime('%Y-%m-%d')}",
        "Actual Avg": round(float(y.mean()), 2),
        "Pred Avg": round(float(lam.mean()), 2),
        "Mean Bias": round(bias, 3),
        "Model MAE": round(mae, 3),
        "League-Mean MAE": round(base_mae, 3),
        "RMSE": round(rmse, 3),
        "O9.5 Brier": round(brier_95, 4),
        "O9.5 Log Loss": round(logloss_95, 4),
        "O9.5 AUC": round(auc_95, 4) if pd.notna(auc_95) else np.nan,
    }
    raw_metrics = {
        "mae_model": mae,
        "mae_baseline": base_mae,
        "brier_95": brier_95,
        "logloss_95": logloss_95,
        "auc_95": auc_95,
    }
    return summary, line_rows, pred_df, raw_metrics


def _compute_league_quality(pred_df: pd.DataFrame) -> dict:
    """
    Classify each league's signal tier on the supplied historical predictions:
      - Red (Low-Signal): AUC < 0.55 or r < 0.08
      - Amber (Watch / Weak): AUC < 0.58 or r < 0.14 or |O9.5 gap| >= 3.0% or Log-Loss gain < 0
      - Green (Strong): AUC >= 0.58 and r >= 0.14 and |O9.5 gap| < 3.0% and Log-Loss gain >= 0
    """
    league_quality = {}
    for lg, grp in pred_df.groupby("league"):
        y = grp["actual_corners"].to_numpy(dtype=float)
        lam = grp["pred_lambda"].to_numpy(dtype=float)
        p95 = np.clip(grp["p_over_9_5"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        y95 = (y > 9.5).astype(float)
        corr = float(np.corrcoef(lam, y)[0, 1]) if (len(y) > 2 and np.std(lam) > 0 and np.std(y) > 0) else 0.0
        auc95 = _roc_auc_score(y95, p95)
        rate95 = float(y95.mean())
        ll_mod = float(-np.mean(y95 * np.log(p95) + (1.0 - y95) * np.log(1.0 - p95)))
        ll_naive = float(-(rate95 * np.log(max(rate95, 1e-6)) + (1.0 - rate95) * np.log(max(1.0 - rate95, 1e-6))))
        ll_gain = ll_naive - ll_mod
        gap95_pct = (rate95 - float(p95.mean())) * 100.0

        if corr < 0.08 or (pd.notna(auc95) and auc95 < 0.55):
            tier, badge = "red", "🔴 Low-Signal"
        elif corr < 0.14 or (pd.notna(auc95) and auc95 < 0.58) or abs(gap95_pct) >= 3.0 or ll_gain < 0.0:
            tier, badge = "amber", "🟡 Watch / Weak"
        else:
            tier, badge = "green", "🟢 Strong"

        league_quality[lg] = {
            "tier": tier,
            "badge": badge,
            "corr": round(corr, 3),
            "auc95": round(auc95, 4) if pd.notna(auc95) else np.nan,
            "ll_gain95": round(ll_gain, 4),
            "gap95_pct": round(gap95_pct, 1),
        }
    return league_quality


def _build_league_eval_table(sub_df: pd.DataFrame, league_quality: dict, train_quality: dict | None = None) -> pd.DataFrame:
    rows = []
    for lg, grp in sub_df.groupby("league"):
        y_g = grp["actual_corners"].to_numpy(dtype=float)
        lam_g = grp["pred_lambda"].to_numpy(dtype=float)
        base_g = grp["base_league_mu"].to_numpy(dtype=float)
        p95_g = np.clip(grp["p_over_9_5"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        y95_g = (y_g > 9.5).astype(float)
        corr = float(np.corrcoef(lam_g, y_g)[0, 1]) if (len(y_g) > 2 and np.std(lam_g) > 0 and np.std(y_g) > 0) else np.nan
        auc95 = _roc_auc_score(y95_g, p95_g)
        rec = {
            "League": lg,
            "Live Tier (70%)": league_quality.get(lg, {}).get("badge", "—"),
            "Matches": len(grp),
            "Actual Avg": round(float(y_g.mean()), 2),
            "Pred Avg": round(float(lam_g.mean()), 2),
            "Mean Bias": round(float(np.mean(lam_g - y_g)), 3),
            "Model MAE": round(float(np.mean(np.abs(lam_g - y_g))), 3),
            "Base MAE": round(float(np.mean(np.abs(base_g - y_g))), 3),
            "O9.5 Log Loss": round(float(-np.mean(y95_g * np.log(p95_g) + (1.0 - y95_g) * np.log(1.0 - p95_g))), 4),
            "Corr (r)": round(corr, 3) if pd.notna(corr) else np.nan,
            "O9.5 AUC": round(auc95, 4) if pd.notna(auc95) else np.nan,
        }
        if train_quality is not None:
            rec["Train-50% Tier"] = train_quality.get(lg, {}).get("badge", "—")
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("O9.5 Log Loss").reset_index(drop=True)


def _build_calibration_table(sub_df: pd.DataFrame) -> pd.DataFrame:
    cal_df = sub_df.copy()
    cal_df["hit_95"] = (cal_df["actual_corners"] > 9.5).astype(float)
    bins = [0.0, 0.35, 0.45, 0.55, 0.65, 1.0]
    labels = ["< 35%", "35% – 45%", "45% – 55%", "55% – 65%", "65%+"]
    cal_df["Prob Bin"] = pd.cut(cal_df["p_over_9_5"], bins=bins, labels=labels, include_lowest=True)
    cal_rows = []
    for b_lbl, grp in cal_df.groupby("Prob Bin", observed=False):
        if grp.empty:
            continue
        avg_p = float(grp["p_over_9_5"].mean()) * 100.0
        hit_r = float(grp["hit_95"].mean()) * 100.0
        cal_rows.append({
            "Pred O9.5 Bin": str(b_lbl),
            "Matches": len(grp),
            "Avg Pred %": round(avg_p, 1),
            "Actual Hit %": round(hit_r, 1),
            "Gap (Actual - Pred)": round(hit_r - avg_p, 1),
        })
    return pd.DataFrame(cal_rows)


def _build_corner_level_stats(eval_predictions: pd.DataFrame, vig_margin: float = 0.05):
    """
    Build per-league Big (Over / b) and Small (Under / s) win rates with Break-Even odds
    and vig-adjusted synthetic benchmark ROI% (vs static league-average odds with `vig_margin`).
    """
    corner_level_stats = {"train": {}, "holdout": {}, "combined": {}}
    corner_level_rows = {"train": [], "holdout": [], "combined": []}

    slices = [
        ("train", eval_predictions[eval_predictions["split"] == "Train (50%)"]),
        ("holdout", eval_predictions[eval_predictions["split"] == "Holdout (20%)"]),
        ("combined", eval_predictions),
    ]
    for sp_key, sub in slices:
        for lg, grp in sub.groupby("league"):
            corner_level_stats[sp_key][lg] = {}
            y = grp["actual_corners"].to_numpy(dtype=float)
            n_tot = len(y)
            for ln in CORNER_STAT_LINES:
                col = f"p_over_{str(ln).replace('.', '_')}"
                p_o = grp[col].to_numpy(dtype=float)
                p_u = 1.0 - p_o
                y_o = y > ln
                y_u = y < ln

                ov_raw_w = int(y_o.sum())
                un_raw_w = int(y_u.sum())
                ov_raw_frac = (ov_raw_w / n_tot) if n_tot else np.nan
                un_raw_frac = (un_raw_w / n_tot) if n_tot else np.nan

                ov_dir_m = p_o >= 0.50
                un_dir_m = p_u > 0.50
                ov_dir_n, ov_dir_w = int(ov_dir_m.sum()), int((y_o & ov_dir_m).sum())
                un_dir_n, un_dir_w = int(un_dir_m.sum()), int((y_u & un_dir_m).sum())

                ov_hc_m = p_o >= 0.55
                un_hc_m = p_u >= 0.55
                ov_hc_n, ov_hc_w = int(ov_hc_m.sum()), int((y_o & ov_hc_m).sum())
                un_hc_n, un_hc_w = int(un_hc_m.sum()), int((y_u & un_hc_m).sum())

                def _pack(rw, rn, dw, dn, hw, hn, r_frac):
                    return {
                        "raw_w": rw, "raw_n": rn,
                        "raw_pct": (rw / rn * 100.0) if rn else np.nan,
                        "raw_be": (rn / rw) if rw else np.nan,
                        "dir_w": dw, "dir_n": dn,
                        "dir_pct": (dw / dn * 100.0) if dn else np.nan,
                        "dir_be": (dn / dw) if dw else np.nan,
                        "dir_sim_roi": _sim_roi_pct(dw, dn, r_frac, vig_margin),
                        "hc_w": hw, "hc_n": hn,
                        "hc_pct": (hw / hn * 100.0) if hn else np.nan,
                        "hc_be": (hn / hw) if hw else np.nan,
                        "hc_sim_roi": _sim_roi_pct(hw, hn, r_frac, vig_margin),
                    }

                corner_level_stats[sp_key][lg][ln] = {
                    "Over": _pack(ov_raw_w, n_tot, ov_dir_w, ov_dir_n, ov_hc_w, ov_hc_n, ov_raw_frac),
                    "Under": _pack(un_raw_w, n_tot, un_dir_w, un_dir_n, un_hc_w, un_hc_n, un_raw_frac),
                }

                corner_level_rows[sp_key].append({
                    "League": lg,
                    "Line": ln,
                    "Big Raw (b)": _fmt_wn_be(ov_raw_w, n_tot),
                    "Small Raw (s)": _fmt_wn_be(un_raw_w, n_tot),
                    "Model Big (P≥50%)": _fmt_wn_roi(ov_dir_w, ov_dir_n, ov_raw_frac, vig_margin),
                    "Model Small (P<50%)": _fmt_wn_roi(un_dir_w, un_dir_n, un_raw_frac, vig_margin),
                    "High-Conv Big (P≥55%)": _fmt_wn_roi(ov_hc_w, ov_hc_n, ov_raw_frac, vig_margin),
                    "High-Conv Small (P≥55%)": _fmt_wn_roi(un_hc_w, un_hc_n, un_raw_frac, vig_margin),
                })

    return (
        corner_level_stats,
        pd.DataFrame(corner_level_rows["train"]),
        pd.DataFrame(corner_level_rows["holdout"]),
        pd.DataFrame(corner_level_rows["combined"]),
    )


def build_corner_level_tables(eval_predictions: pd.DataFrame, vig_margin: float = 0.05) -> dict:
    """Public helper for Tab 1 / Tab 4 to toggle synthetic vig benchmark (e.g. 5% vs 7%)."""
    _, tr_df, ho_df, cb_df = _build_corner_level_stats(eval_predictions, vig_margin=vig_margin)
    return {"train": tr_df, "holdout": ho_df, "combined": cb_df}


def evaluate_holdout_play_worth(
    bundle: dict,
    league: str,
    line: float,
    side: str,
    model_prob: float,
    offered_odds: float | None = None,
    vig_margin: float = 0.07,
    min_n: int = 15,
) -> dict:
    """
    Look up Unseen Holdout (20%) & Combined (70%) win-rate + ROI% stats for a given (league, line, side):
      - `ho_roi_at_odds`: exact ROI% of the unseen Holdout 20% win rate at today's offered odds
        (flags low-odds traps where a 58–60% win rate still loses money at e.g. 1.55 odds).
      - `ho_sim_roi`: vig-adjusted synthetic benchmark ROI% against league base rate.
    """
    suffix = "b" if str(side).lower().startswith("o") else "s"
    side_key = "Over" if suffix == "b" else "Under"
    nearest_line = min(CORNER_STAT_LINES, key=lambda x: abs(x - float(line)))
    exact_match = abs(nearest_line - float(line)) < 1e-6
    short_code = f"{float(line):.1f}{suffix}"
    ref_code = short_code if exact_match else f"~{nearest_line:.1f}{suffix}"

    ho_map = bundle.get("corner_level_stats", {}).get("holdout", {}).get(league, {})
    cb_map = bundle.get("corner_level_stats", {}).get("combined", {}).get(league, {})
    lg_q = bundle.get("league_quality", {}).get(league, {"tier": "amber", "badge": "🟡 Standard"})

    ho_rec = ho_map.get(nearest_line, {}).get(side_key)
    cb_rec = cb_map.get(nearest_line, {}).get(side_key)

    if not ho_rec:
        return {
            "short_code": short_code,
            "tier": "amber",
            "tag": "🟡 No HO Ref",
            "ho_wr_cell": f"{short_code}: N/A",
            "ho_sim_roi_cell": "—",
            "odds_vs_be_cell": "—",
            "ho_roi_cell": "—",
            "ho_roi_at_odds": np.nan,
            "ho_sim_roi": np.nan,
            "worth_cell": f"{short_code} → N/A",
            "worth_short": f"{short_code} N/A",
            "model_wn": "—",
            "raw_wn": "—",
            "combined_wn": "—",
            "be_odds": np.nan,
            "basis": "None",
        }

    if model_prob >= 0.55 and ho_rec["hc_n"] >= min_n:
        w, n, pct, be = ho_rec["hc_w"], ho_rec["hc_n"], ho_rec["hc_pct"], ho_rec["hc_be"]
        basis = "HO P≥55%"
        cb_w, cb_n = (cb_rec["hc_w"], cb_rec["hc_n"]) if cb_rec else (0, 0)
    elif model_prob >= 0.50 and ho_rec["dir_n"] >= min_n:
        w, n, pct, be = ho_rec["dir_w"], ho_rec["dir_n"], ho_rec["dir_pct"], ho_rec["dir_be"]
        basis = "HO Dir"
        cb_w, cb_n = (cb_rec["dir_w"], cb_rec["dir_n"]) if cb_rec else (0, 0)
    else:
        w, n, pct, be = ho_rec["raw_w"], ho_rec["raw_n"], ho_rec["raw_pct"], ho_rec["raw_be"]
        basis = "HO Raw"
        cb_w, cb_n = (cb_rec["raw_w"], cb_rec["raw_n"]) if cb_rec else (0, 0)

    raw_wn = _fmt_wn(ho_rec["raw_w"], ho_rec["raw_n"])
    model_wn = _fmt_wn(w, n)
    combined_wn = _fmt_wn(cb_w, cb_n) if cb_n > 0 else "—"

    raw_frac = (ho_rec["raw_w"] / ho_rec["raw_n"]) if ho_rec["raw_n"] else np.nan
    ho_sim_roi = _sim_roi_pct(w, n, raw_frac, vig_margin)
    has_odds = (offered_odds is not None) and pd.notna(offered_odds) and float(offered_odds) > 1.0
    ho_roi_at_odds = ((w / n) * float(offered_odds) - 1.0) * 100.0 if (n > 0 and has_odds) else np.nan

    lift_vs_raw = (pct - ho_rec["raw_pct"]) if (pd.notna(pct) and pd.notna(ho_rec["raw_pct"])) else 0.0
    if lg_q.get("tier") == "red":
        tier, tag = "red", "🔴 Caution"
    elif pd.notna(ho_roi_at_odds) and ho_roi_at_odds < 0.0 and pd.notna(be):
        tier, tag = "amber", f"🟡 Low Odds (<BE {be:.2f})"
    elif basis != "HO Raw" and n >= 20 and lift_vs_raw >= 5.0 and pct >= 52.0:
        tier, tag = "green", "🟢 Top Edge"
    elif basis != "HO Raw" and n >= min_n and lift_vs_raw >= 2.0 and pct >= 50.0:
        tier, tag = "green", "🟢 Good Edge"
    elif basis != "HO Raw" and n >= 20 and (pct < 50.0 or lift_vs_raw <= -2.0):
        tier, tag = "amber", "🟡 Bias Watch"
    else:
        tier, tag = "amber", "🟡 Standard"

    ho_wr_cell = f"{ref_code}: {pct:.1f}% ({w}/{n})" if pd.notna(pct) else f"{ref_code}: {model_wn}"
    ho_sim_roi_cell = f"{ho_sim_roi:+.1f}%" if pd.notna(ho_sim_roi) else "—"

    if has_odds and pd.notna(be):
        o_f = float(offered_odds)
        be_f = float(be)
        if o_f - be_f > 0.004:
            odds_vs_be_cell = f"🟢{be_f:.2f}"
        elif o_f - be_f < -0.004:
            odds_vs_be_cell = f"🔴{be_f:.2f}"
        else:
            odds_vs_be_cell = f"⚪{be_f:.2f}"
    elif pd.notna(be):
        odds_vs_be_cell = f"{float(be):.2f}"
    else:
        odds_vs_be_cell = "—"

    if pd.notna(ho_roi_at_odds) and pd.notna(ho_sim_roi):
        ho_roi_cell = f"{ho_roi_at_odds:+.1f}% @{float(offered_odds):.2f} | Sim {ho_sim_roi:+.1f}%"
    elif pd.notna(ho_roi_at_odds):
        ho_roi_cell = f"{ho_roi_at_odds:+.1f}% @{float(offered_odds):.2f}"
    elif pd.notna(ho_sim_roi):
        ho_roi_cell = f"Sim {ho_sim_roi:+.1f}%"
    else:
        ho_roi_cell = "—"

    roi_note = f", HO ROI {ho_roi_at_odds:+.1f}%" if pd.notna(ho_roi_at_odds) else ""
    worth_short = (
        f"{ref_code} → {model_wn} ({lift_vs_raw:+.1f}% vs Lg{roi_note})"
        if basis != "HO Raw"
        else f"{ref_code} → {model_wn}{roi_note}"
    )
    if basis != "HO Raw" and model_wn != raw_wn:
        worth_cell = f"{ref_code} → {model_wn} ({basis}, {lift_vs_raw:+.1f}% vs Lg {raw_wn})"
    else:
        worth_cell = f"{ref_code} → {raw_wn} (Lg HO)"

    return {
        "short_code": short_code,
        "tier": tier,
        "tag": tag,
        "ho_wr_cell": ho_wr_cell,
        "ho_sim_roi_cell": ho_sim_roi_cell,
        "odds_vs_be_cell": odds_vs_be_cell,
        "ho_roi_cell": ho_roi_cell,
        "ho_roi_at_odds": round(float(ho_roi_at_odds), 1) if pd.notna(ho_roi_at_odds) else np.nan,
        "ho_sim_roi": round(float(ho_sim_roi), 1) if pd.notna(ho_sim_roi) else np.nan,
        "worth_cell": worth_cell,
        "worth_short": worth_short,
        "model_wn": model_wn,
        "raw_wn": raw_wn,
        "combined_wn": combined_wn,
        "be_odds": round(float(be), 2) if pd.notna(be) else np.nan,
        "basis": basis,
    }


@st.cache_resource(show_spinner=False)
def train_polyu_bundle(_raw_df: pd.DataFrame, n_rows: int, max_date_str: str) -> dict:
    """
    Train dual PolyU Negative Binomial + Shape models across Big Five leagues:
      1) Validation Model (strict 30% Pre-Train / 50% Train / 20% Holdout) for Tab 4 & Holdout Edge tags.
      2) Production Model (causal exponentially decayed rolling anchors + latest matches up to today).
    """
    df = _raw_df.sort_values(
        ["Date", "league", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True).copy()

    tgs, sups = [], []
    for row in df.itertuples(index=False):
        tg, sup = extract_tg_sup(
            [row.odds_h, row.odds_d, row.odds_a],
            [row.odds_o, row.odds_u],
            goal_line=2.5,
        )
        tgs.append(tg)
        sups.append(sup)
    df["TG"] = tgs
    df["SUP"] = sups

    prod_hl_days = 120.0
    # Pass 0: get strictly-prior league baselines to fit score-state gamma WITHOUT Holdout leakage
    base_probe, _, _ = add_rolling_team_features(
        df, window=10, venue_window=8, lg_base_hl_days=prod_hl_days,
        use_red_downweight=False, gamma_score=0.0, use_opp_adj=False, min_prior=3,
    )
    n_probe = len(base_probe)
    gamma_val = _fit_score_state_gamma(base_probe.iloc[int(n_probe * 0.30) : int(n_probe * 0.80)])
    gamma_prod = _fit_score_state_gamma(base_probe.iloc[min(max(int(n_probe * 0.15), 250), int(n_probe * 0.30)) :])

    # Validation features use gamma_val (fitted strictly on Train 50% — zero Holdout peeking)
    feat_df, _, _ = add_rolling_team_features(
        df, window=10, venue_window=8, lg_base_hl_days=prod_hl_days,
        use_red_downweight=False, gamma_score=gamma_val, use_opp_adj=True, min_prior=3,
    )
    # Production features & live team_stats use gamma_prod (fitted through latest historical match)
    feat_prod_df, team_stats, league_defaults = add_rolling_team_features(
        df, window=10, venue_window=8, lg_base_hl_days=prod_hl_days,
        use_red_downweight=False, gamma_score=gamma_prod, use_opp_adj=True, min_prior=3,
    )

    n = len(feat_df)
    i_pre = int(n * 0.30)
    i_trn = int(n * 0.80)

    # Causal 120d-HL weekly league encoding (strictly past < week_start for every match)
    causal_df = _compute_causal_league_encoding(
        feat_df, m_mean=35.0, m_shape=100.0, rolling_days=730, half_life_days=prod_hl_days
    )
    causal_prod_df = _compute_causal_league_encoding(
        feat_prod_df, m_mean=35.0, m_shape=100.0, rolling_days=730, half_life_days=prod_hl_days
    )

    pretrain_df = feat_df.iloc[:i_pre]
    train_causal_df = causal_df.iloc[i_pre:i_trn]
    test_causal_df = causal_df.iloc[i_trn:]

    # 1) Validation Model — uses the EXACT same causal 120d HL offset architecture as Production
    model = PolyUNegBinCornerModel(l2_reg=0.5, m_kappa=120.0, kappa_cap=80.0).fit(train_causal_df)
    train_sum, train_lines, train_preds, _ = _evaluate_split(model, train_causal_df, "Train (50%)")
    test_sum, test_lines, test_preds, test_raw = _evaluate_split(model, test_causal_df, "Holdout (20%)")

    # Frozen 30% Pre-Train encoder kept strictly as transparency/reference benchmark
    pretrain_encoder = LeagueTargetEncoder(m_mean=50.0, m_shape=100.0, kappa_cap=80.0).fit(pretrain_df)
    val_anchor_end = feat_df.iloc[i_trn - 1]["Date"]
    val_anchor_df = feat_df[
        (feat_df["Date"] <= val_anchor_end)
        & (feat_df["Date"] >= (val_anchor_end - pd.Timedelta(days=730)))
    ]
    if len(val_anchor_df) < 500:
        val_anchor_df = pretrain_df
    encoder = LeagueTargetEncoder(m_mean=35.0, m_shape=100.0, kappa_cap=80.0).fit(
        val_anchor_df, half_life_days=prod_hl_days, ref_date=val_anchor_end
    )

    frozen_ref_train = pretrain_encoder.transform(feat_df.iloc[i_pre:i_trn])
    frozen_ref_test = pretrain_encoder.transform(feat_df.iloc[i_trn:])
    frozen_ref_model = PolyUNegBinCornerModel(l2_reg=0.5, m_kappa=120.0, kappa_cap=80.0).fit(frozen_ref_train)
    frozen_ho_sum, _, _, _ = _evaluate_split(frozen_ref_model, frozen_ref_test, "Holdout Ref (Frozen 30%)")

    mae_model = test_raw["mae_model"]
    mae_base = test_raw["mae_baseline"]
    brier_95 = test_raw["brier_95"]
    logloss_95 = test_raw["logloss_95"]

    eval_predictions = pd.concat([train_preds, test_preds], ignore_index=True)

    comb_y = eval_predictions["actual_corners"].to_numpy(dtype=float)
    comb_lam = eval_predictions["pred_lambda"].to_numpy(dtype=float)
    comb_base = eval_predictions["base_league_mu"].to_numpy(dtype=float)
    comb_err = comb_lam - comb_y
    comb_p95 = np.clip(eval_predictions["p_over_9_5"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    comb_y95 = (comb_y > 9.5).astype(float)
    comb_sum = {
        "Split": "Combined (70%)",
        "Matches": len(comb_y),
        "Date Range": f"{eval_predictions['date'].min()} → {eval_predictions['date'].max()}",
        "Actual Avg": round(float(comb_y.mean()), 2),
        "Pred Avg": round(float(comb_lam.mean()), 2),
        "Mean Bias": round(float(comb_err.mean()), 3),
        "Model MAE": round(float(np.abs(comb_err).mean()), 3),
        "League-Mean MAE": round(float(np.abs(comb_base - comb_y).mean()), 3),
        "RMSE": round(float(np.sqrt(np.mean(comb_err ** 2))), 3),
        "O9.5 Brier": round(float(np.mean((comb_y95 - comb_p95) ** 2)), 4),
        "O9.5 Log Loss": round(float(-np.mean(comb_y95 * np.log(comb_p95) + (1.0 - comb_y95) * np.log(1.0 - comb_p95))), 4),
        "O9.5 AUC": round(_roc_auc_score(comb_y95, comb_p95), 4),
    }

    split_summary = pd.DataFrame([train_sum, test_sum, frozen_ho_sum, comb_sum])
    multiline_summary = pd.DataFrame(train_lines + test_lines)

    # Live trading tier uses ALL pre-2027 historical eval (Combined 70%) so smaller leagues like Bundesliga
    # don't flip red on a noisy 450-match slice; Train-50% tier is also tracked for unbiased filter auditing.
    league_quality_train = _compute_league_quality(train_preds)
    league_quality = _compute_league_quality(eval_predictions)
    league_train_summary = _build_league_eval_table(train_preds, league_quality, league_quality_train)
    league_holdout_summary = _build_league_eval_table(test_preds, league_quality, league_quality_train)
    league_combined_summary = _build_league_eval_table(eval_predictions, league_quality, league_quality_train)
    calibration_train_95 = _build_calibration_table(train_preds)
    calibration_95 = _build_calibration_table(test_preds)
    calibration_combined_95 = _build_calibration_table(eval_predictions)
    corner_level_stats, corner_level_train, corner_level_holdout, corner_level_combined = (
        _build_corner_level_stats(eval_predictions, vig_margin=0.05)
    )

    # 2) Live Production Model (Causal 120d-HL Decayed Rolling Encoding -> Latest Match)
    i_prod_start = min(max(int(n * 0.15), 250), i_pre)
    prod_train_df = causal_prod_df.iloc[i_prod_start:]
    prod_model = PolyUNegBinCornerModel(l2_reg=0.5, m_kappa=120.0, kappa_cap=80.0).fit(prod_train_df)

    max_dt = feat_df["Date"].max()
    prod_anchor_df = feat_df[feat_df["Date"] >= (max_dt - pd.Timedelta(days=730))]
    if len(prod_anchor_df) < 500:
        prod_anchor_df = feat_df.iloc[i_pre:]
    prod_encoder = LeagueTargetEncoder(m_mean=35.0, m_shape=100.0, kappa_cap=80.0).fit(
        prod_anchor_df, half_life_days=prod_hl_days, ref_date=max_dt
    )

    # Reference flat 550d encoder for Tab 4 Anchor Comparison transparency
    flat550_df = feat_df[feat_df["Date"] >= (max_dt - pd.Timedelta(days=550))]
    if len(flat550_df) < 500:
        flat550_df = feat_df.iloc[i_pre:]
    flat550_encoder = LeagueTargetEncoder(m_mean=50.0, m_shape=100.0, kappa_cap=80.0).fit(flat550_df)

    lg_rows = []
    anchor_rows = []
    cond_kappa_rows = []
    league_info = {}
    for lg, grp in feat_df.groupby("league"):
        yc = grp["total_corners"].to_numpy(dtype=float)
        mu_k = float(yc.mean())
        vmr_k = float(yc.var(ddof=1) / mu_k) if mu_k > 0 else np.nan
        enc_mu_val = float(np.exp(pretrain_encoder.mean_map_.get(lg, pretrain_encoder.global_log_mean_)))
        enc_kap_val = float(np.exp(pretrain_encoder.shape_map_.get(lg, pretrain_encoder.global_log_kappa_)))
        flat_mu_val = float(np.exp(flat550_encoder.mean_map_.get(lg, flat550_encoder.global_log_mean_)))
        flat_kap_val = float(np.exp(flat550_encoder.shape_map_.get(lg, flat550_encoder.global_log_kappa_)))
        prod_mu_val = float(np.exp(prod_encoder.mean_map_.get(lg, prod_encoder.global_log_mean_)))
        prod_kap_val = float(np.exp(prod_model.cond_log_kappa_map_.get(lg, prod_model.global_cond_log_kappa_)))
        val_kap_val = float(np.exp(model.cond_log_kappa_map_.get(lg, model.global_cond_log_kappa_)))
        prod_tm_kap_val = float(np.exp(prod_model.team_cond_log_kappa_map_.get(lg, prod_model.global_team_cond_log_kappa_)))
        latest_lg_dt = grp["Date"].max().strftime("%Y-%m-%d")

        league_info[lg] = {
            "matches": len(yc),
            "avg_corners": mu_k,
            "vmr": vmr_k,
            "kappa": val_kap_val,
            "prod_mu": prod_mu_val,
            "prod_kappa": prod_kap_val,
            "prod_team_kappa": prod_tm_kap_val,
            "latest_date": latest_lg_dt,
            "quality": league_quality.get(lg, {}),
        }
        lg_rows.append({
            "League": lg,
            "Matches": len(yc),
            "Avg Corners": round(mu_k, 2),
            "Var/Mean (VMR)": round(vmr_k, 3),
            "Enc. Kappa (30%)": round(enc_kap_val, 1),
            "Prod Anchor μ": round(prod_mu_val, 2),
            "Prod Kappa": round(prod_kap_val, 1),
            "Latest Match": latest_lg_dt,
        })
        anchor_rows.append({
            "League": lg,
            "Pre-Train μ (30%)": round(enc_mu_val, 2),
            "Flat 550d μ": round(flat_mu_val, 2),
            "Decayed 120d HL μ": round(prod_mu_val, 2),
            "Shift (Decayed - Pre)": round(prod_mu_val - enc_mu_val, 2),
            "Pre-Train κ": round(enc_kap_val, 1),
            "Flat 550d κ": round(flat_kap_val, 1),
            "Prod Cond. κ": round(prod_kap_val, 1),
        })
        cond_kappa_rows.append({
            "League": lg,
            "Val Cond. κ (Train 50%)": round(val_kap_val, 1),
            "Prod Cond. κ (100%)": round(prod_kap_val, 1),
            "Team Cond. κ (Prod)": round(prod_tm_kap_val, 1),
            "Val VMR (at μ)": round(1.0 + mu_k / val_kap_val, 3),
            "Prod VMR (at μ)": round(1.0 + mu_k / prod_kap_val, 3),
        })

    league_summary = pd.DataFrame(lg_rows).sort_values("Avg Corners", ascending=False).reset_index(drop=True)
    anchor_comparison = pd.DataFrame(anchor_rows).sort_values("Decayed 120d HL μ", ascending=False).reset_index(drop=True)
    cond_kappa_summary = pd.DataFrame(cond_kappa_rows).sort_values("Prod Cond. κ (100%)", ascending=False).reset_index(drop=True)

    # Season-by-season breakdown (Aug–Jul European football calendar)
    season_work = feat_df.copy()
    start_yr = np.where(season_work["Date"].dt.month >= 8, season_work["Date"].dt.year, season_work["Date"].dt.year - 1)
    season_work["Season"] = [f"{y % 100:02d}/{(y + 1) % 100:02d}" for y in start_yr]

    s_rows = []
    for (lg, ssn), grp in season_work.groupby(["league", "Season"]):
        yc = grp["total_corners"].to_numpy(dtype=float)
        mu_s = float(yc.mean())
        vmr_s = float(yc.var(ddof=1) / mu_s) if (len(yc) > 1 and mu_s > 0) else np.nan
        s_rows.append({
            "League": lg,
            "Season": ssn,
            "Matches": len(yc),
            "Avg Corners": round(mu_s, 2),
            "Var/Mean (VMR)": round(vmr_s, 3) if pd.notna(vmr_s) else np.nan,
        })
    season_summary = pd.DataFrame(s_rows).sort_values(["League", "Season"]).reset_index(drop=True)
    season_pivot = (
        season_summary.pivot(index="League", columns="Season", values="Avg Corners")
        .reindex(league_summary["League"])
        .reset_index()
    )

    return {
        "model": model,
        "encoder": encoder,
        "prod_model": prod_model,
        "prod_encoder": prod_encoder,
        "prod_meta": {
            "train_n": len(prod_train_df),
            "train_date_min": prod_train_df["Date"].min().strftime("%Y-%m-%d"),
            "train_date_max": prod_train_df["Date"].max().strftime("%Y-%m-%d"),
            "anchor_n": len(prod_anchor_df),
            "anchor_date_min": prod_anchor_df["Date"].min().strftime("%Y-%m-%d"),
            "anchor_date_max": prod_anchor_df["Date"].max().strftime("%Y-%m-%d"),
            "anchor_mode": "120d HL Decay (730d win)",
            "gamma_val": round(gamma_val, 4),
            "gamma_prod": round(gamma_prod, 4),
        },
        "anchor_comparison": anchor_comparison,
        "cond_kappa_summary": cond_kappa_summary,
        "team_stats": team_stats,
        "league_defaults": league_defaults,
        "league_info": league_info,
        "league_quality": league_quality,
        "league_quality_train": league_quality_train,
        "league_summary": league_summary,
        "season_summary": season_summary,
        "season_pivot": season_pivot,
        "split_summary": split_summary,
        "multiline_summary": multiline_summary,
        "league_train_summary": league_train_summary,
        "league_holdout_summary": league_holdout_summary,
        "league_combined_summary": league_combined_summary,
        "calibration_train_95": calibration_train_95,
        "calibration_95": calibration_95,
        "calibration_combined_95": calibration_combined_95,
        "corner_level_stats": corner_level_stats,
        "corner_level_train": corner_level_train,
        "corner_level_holdout": corner_level_holdout,
        "corner_level_combined": corner_level_combined,
        "eval_predictions": eval_predictions,
        "metrics": {
            "total_matches": n,
            "pre_n": len(pretrain_df),
            "train_n": len(train_causal_df),
            "test_n": len(test_causal_df),
            "mae_model": mae_model,
            "mae_baseline": mae_base,
            "brier_95": brier_95,
            "logloss_95": logloss_95,
            "date_min": feat_df["Date"].min().strftime("%Y-%m-%d"),
            "date_max": feat_df["Date"].max().strftime("%Y-%m-%d"),
            "pre_date_min": pretrain_df["Date"].min().strftime("%Y-%m-%d"),
            "pre_date_max": pretrain_df["Date"].max().strftime("%Y-%m-%d"),
            "train_date_min": train_causal_df["Date"].min().strftime("%Y-%m-%d"),
            "train_date_max": train_causal_df["Date"].max().strftime("%Y-%m-%d"),
            "test_date_min": test_causal_df["Date"].min().strftime("%Y-%m-%d"),
            "test_date_max": test_causal_df["Date"].max().strftime("%Y-%m-%d"),
        },
        "updated_at": now_hkt().strftime("%Y-%m-%d %H:%M HKT"),
    }


# ============================================================
# 6. Auto-Settlement Matching
# ============================================================

def find_match_result_for_bet(bet_row: pd.Series, results_df: pd.DataFrame) -> dict | None:
    """Match a pending bet to a finished match in football-data.co.uk within +-3 days."""
    if results_df.empty:
        return None

    valid_teams = sorted(set(results_df["HomeTeam"]).union(set(results_df["AwayTeam"])))
    h_norm, h_ok = normalize_team_name(str(bet_row["home_team"]), valid_teams)
    a_norm, a_ok = normalize_team_name(str(bet_row["away_team"]), valid_teams)
    if not (h_ok and a_ok):
        return None

    bet_dt = pd.to_datetime(bet_row["match_date"], errors="coerce")
    candidates = results_df[(results_df["HomeTeam"] == h_norm) & (results_df["AwayTeam"] == a_norm)]
    if candidates.empty:
        return None

    if pd.notna(bet_dt):
        candidates = candidates.copy()
        candidates["day_diff"] = (candidates["Date"] - bet_dt).abs().dt.days
        candidates = candidates[candidates["day_diff"] <= 3].sort_values("day_diff")
        if candidates.empty:
            return None

    m = candidates.iloc[0]
    hc = int(m["HC"])
    ac = int(m["AC"])
    tot_c = hc + ac

    fthg = int(m["FTHG"]) if pd.notna(m["FTHG"]) else None
    ftag = int(m["FTAG"]) if pd.notna(m["FTAG"]) else None
    hthg = int(m["HTHG"]) if pd.notna(m["HTHG"]) else None
    htag = int(m["HTAG"]) if pd.notna(m["HTAG"]) else None

    grade = grade_bet_outcome(
        bet_side=str(bet_row["bet_side"]),
        line=float(bet_row["line"]),
        actual_total_corners=tot_c,
        odds=float(bet_row["odds"]),
        flat_stake=float(bet_row["flat_stake"] or 0.0),
        conf_stake=float(bet_row["conf_stake"] or 0.0),
    )

    return {
        **grade,
        "actual_home_corners": hc,
        "actual_away_corners": ac,
        "actual_total_corners": tot_c,
        "ht_score": f"{hthg}-{htag}" if (hthg is not None and htag is not None) else None,
        "ft_score": f"{fthg}-{ftag}" if (fthg is not None and ftag is not None) else None,
        "ht_no_goal": bool(hthg == 0 and htag == 0) if (hthg is not None and htag is not None) else None,
        "ft_no_goal": bool(fthg == 0 and ftag == 0) if (fthg is not None and ftag is not None) else None,
        "any_team_no_goal": bool(fthg == 0 or ftag == 0) if (fthg is not None and ftag is not None) else None,
        "home_shots": int(m["HS"]) if pd.notna(m["HS"]) else None,
        "away_shots": int(m["AS"]) if pd.notna(m["AS"]) else None,
        "home_sot": int(m["HST"]) if pd.notna(m["HST"]) else None,
        "away_sot": int(m["AST"]) if pd.notna(m["AST"]) else None,
        "home_red": int(m["HR"]) if pd.notna(m["HR"]) else None,
        "away_red": int(m["AR"]) if pd.notna(m["AR"]) else None,
    }


def _to_opt_int(val) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(round(float(str(val).strip())))
    except (TypeError, ValueError):
        return None


_CLUB_NOISE_TOKENS = {
    "fc", "cf", "sc", "sv", "us", "ac", "as", "ss", "rc", "rcd", "ud", "cd", "ca",
    "afc", "cfc", "bc", "ssc", "acf", "vfl", "vfb", "tsg", "fsv", "deportivo", "calcio",
    "1", "04", "05", "07", "96", "1846", "1899", "1907", "1913", "29",
}


def _strip_club_tokens(clean_key: str) -> str:
    kept = [tok for tok in clean_key.split() if tok not in _CLUB_NOISE_TOKENS]
    return " ".join(kept) if kept else clean_key


def _espn_team_matches(bet_name: str, espn_name: str) -> bool:
    """Match a ledger/FD team name against an ESPN displayName via aliases, club-token stripping, and fuzzy check."""
    bk = _clean_name_key(bet_name)
    ek = _clean_name_key(espn_name)
    if not bk or not ek:
        return False
    b_alias = TEAM_NAME_ALIASES.get(bk) or TEAM_NAME_ALIASES.get(_strip_club_tokens(bk)) or bet_name
    e_alias = TEAM_NAME_ALIASES.get(ek) or TEAM_NAME_ALIASES.get(_strip_club_tokens(ek)) or espn_name
    b_canon = _clean_name_key(b_alias)
    e_canon = _clean_name_key(e_alias)
    if b_canon == e_canon:
        return True
    b_core = _strip_club_tokens(b_canon)
    e_core = _strip_club_tokens(e_canon)
    if len(b_core) >= 4 and b_core == e_core:
        return True
    if difflib.SequenceMatcher(None, b_canon, e_canon).ratio() >= 0.78:
        return True
    if len(b_core) >= 4 and len(e_core) >= 4 and difflib.SequenceMatcher(None, b_core, e_core).ratio() >= 0.84:
        return True
    return False


def _espn_stat_map(stat_list) -> dict:
    out = {}
    for item in (stat_list or []):
        if isinstance(item, dict) and item.get("name"):
            out[str(item["name"])] = item.get("displayValue")
    return out


def find_espn_result_for_bet(bet_row: pd.Series, espn_cache: dict | None = None) -> dict | None:
    """
    Key-free same-day fallback settler using ESPN's public soccer scoreboard & summary JSON.
    Updates within minutes of full-time with corners, FT/HT score, shots, SoT, and red cards.
    """
    league = str(bet_row.get("league", "")).strip()
    cfg = LEAGUE_CONFIG.get(league) or {}
    slug = cfg.get("espn_slug")
    if not slug:
        return None

    bet_dt = pd.to_datetime(bet_row.get("match_date"), errors="coerce")
    if pd.isna(bet_dt):
        return None

    cache = espn_cache if espn_cache is not None else {}
    headers = {"User-Agent": "Mozilla/5.0"}
    base_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}"

    target_home = str(bet_row.get("home_team", "")).strip()
    target_away = str(bet_row.get("away_team", "")).strip()

    # Search -1d, 0d, +1d to absorb HKT vs UTC kickoff date differences
    candidate_dates = [
        (bet_dt + pd.Timedelta(days=offset)).strftime("%Y%m%d")
        for offset in (-1, 0, 1)
    ]

    matched_event = None
    matched_comp = None
    matched_h = None
    matched_a = None

    for ymd in candidate_dates:
        ck = (slug, ymd)
        if ck not in cache:
            try:
                r = requests.get(f"{base_url}/scoreboard", params={"dates": ymd}, headers=headers, timeout=12)
                cache[ck] = r.json().get("events", []) if r.status_code == 200 else []
            except Exception:
                cache[ck] = []

        for ev in cache[ck]:
            comp = (ev.get("competitions") or [{}])[0]
            st_type = ((comp.get("status") or {}).get("type") or {})
            st_name = str(st_type.get("name", "")).upper()
            if not st_type.get("completed") or "POSTPON" in st_name or "CANCEL" in st_name or "ABANDON" in st_name:
                continue
            competitors = comp.get("competitors") or []
            h_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
            a_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not h_comp or not a_comp:
                continue
            h_name = str((h_comp.get("team") or {}).get("displayName", "")).strip()
            a_name = str((a_comp.get("team") or {}).get("displayName", "")).strip()
            if _espn_team_matches(target_home, h_name) and _espn_team_matches(target_away, a_name):
                matched_event = ev
                matched_comp = comp
                matched_h = h_comp
                matched_a = a_comp
                break
        if matched_event is not None:
            break

    if matched_event is None:
        return None

    h_stats = _espn_stat_map(matched_h.get("statistics"))
    a_stats = _espn_stat_map(matched_a.get("statistics"))
    hc = _to_opt_int(h_stats.get("wonCorners"))
    ac = _to_opt_int(a_stats.get("wonCorners"))
    fthg = _to_opt_int(matched_h.get("score"))
    ftag = _to_opt_int(matched_a.get("score"))
    h_shots = _to_opt_int(h_stats.get("totalShots"))
    a_shots = _to_opt_int(a_stats.get("totalShots"))
    h_sot = _to_opt_int(h_stats.get("shotsOnTarget"))
    a_sot = _to_opt_int(a_stats.get("shotsOnTarget"))
    h_red = _to_opt_int(h_stats.get("redCards"))
    a_red = _to_opt_int(a_stats.get("redCards"))
    hthg = None
    htag = None

    # Fetch single-match summary to fill HT score, red cards, and confirm corners if absent on scoreboard
    ev_id = matched_event.get("id")
    if ev_id:
        try:
            sr = requests.get(f"{base_url}/summary", params={"event": str(ev_id)}, headers=headers, timeout=12)
            if sr.status_code == 200:
                sdata = sr.json()
                for tb in ((sdata.get("boxscore") or {}).get("teams") or []):
                    tmap = _espn_stat_map(tb.get("statistics"))
                    if tb.get("homeAway") == "home":
                        if hc is None:
                            hc = _to_opt_int(tmap.get("wonCorners"))
                        if h_shots is None:
                            h_shots = _to_opt_int(tmap.get("totalShots"))
                        if h_sot is None:
                            h_sot = _to_opt_int(tmap.get("shotsOnTarget"))
                        if h_red is None:
                            h_red = _to_opt_int(tmap.get("redCards"))
                    elif tb.get("homeAway") == "away":
                        if ac is None:
                            ac = _to_opt_int(tmap.get("wonCorners"))
                        if a_shots is None:
                            a_shots = _to_opt_int(tmap.get("totalShots"))
                        if a_sot is None:
                            a_sot = _to_opt_int(tmap.get("shotsOnTarget"))
                        if a_red is None:
                            a_red = _to_opt_int(tmap.get("redCards"))

                hcomp = ((sdata.get("header") or {}).get("competitions") or [{}])[0]
                for c in (hcomp.get("competitors") or []):
                    lscores = c.get("linescores") or []
                    if lscores and isinstance(lscores[0], dict):
                        ht_val = _to_opt_int(lscores[0].get("displayValue"))
                        if c.get("homeAway") == "home":
                            hthg = ht_val
                        elif c.get("homeAway") == "away":
                            htag = ht_val
        except Exception:
            pass

    if hc is None or ac is None:
        return None

    tot_c = hc + ac
    grade = grade_bet_outcome(
        bet_side=str(bet_row["bet_side"]),
        line=float(bet_row["line"]),
        actual_total_corners=tot_c,
        odds=float(bet_row["odds"]),
        flat_stake=float(bet_row["flat_stake"] or 0.0),
        conf_stake=float(bet_row["conf_stake"] or 0.0),
    )

    return {
        **grade,
        "actual_home_corners": hc,
        "actual_away_corners": ac,
        "actual_total_corners": tot_c,
        "ht_score": f"{hthg}-{htag}" if (hthg is not None and htag is not None) else None,
        "ft_score": f"{fthg}-{ftag}" if (fthg is not None and ftag is not None) else None,
        "ht_no_goal": bool(hthg == 0 and htag == 0) if (hthg is not None and htag is not None) else None,
        "ft_no_goal": bool(fthg == 0 and ftag == 0) if (fthg is not None and ftag is not None) else None,
        "any_team_no_goal": bool(fthg == 0 or ftag == 0) if (fthg is not None and ftag is not None) else None,
        "home_shots": h_shots,
        "away_shots": a_shots,
        "home_sot": h_sot,
        "away_sot": a_sot,
        "home_red": h_red,
        "away_red": a_red,
    }


# ============================================================
# 7. Live Upcoming Fixtures & Odds (The Odds API v4 — EU Only)
# ============================================================

def _extract_eu_prices(bookmakers, home_team, away_team):
    """Prioritize Pinnacle; fall back to EU bookmaker median."""
    def parse_one(bm):
        h2h = None
        totals = None
        for mkt in bm.get("markets", []):
            key = mkt.get("key")
            outcomes = mkt.get("outcomes", [])
            if key == "h2h":
                o_h = o_d = o_a = None
                for oc in outcomes:
                    nm = str(oc.get("name", "")).strip()
                    pr = oc.get("price")
                    if pr is None or pr <= 1.0:
                        continue
                    if nm == home_team:
                        o_h = float(pr)
                    elif nm == away_team:
                        o_a = float(pr)
                    elif nm.lower() == "draw":
                        o_d = float(pr)
                if o_h and o_d and o_a:
                    h2h = (o_h, o_d, o_a)
            elif key == "totals":
                by_pt = {}
                for oc in outcomes:
                    nm = str(oc.get("name", "")).strip().lower()
                    pt = oc.get("point")
                    pr = oc.get("price")
                    if pt is None or pr is None or pr <= 1.0:
                        continue
                    by_pt.setdefault(float(pt), {})[nm] = float(pr)
                valid_pts = [pt for pt, d in by_pt.items() if "over" in d and "under" in d]
                if valid_pts:
                    best_pt = min(valid_pts, key=lambda x: abs(x - 2.5))
                    totals = (best_pt, by_pt[best_pt]["over"], by_pt[best_pt]["under"])
        return h2h, totals

    pinn_h2h = pinn_tot = None
    all_h2h, all_tot = [], []
    for bm in bookmakers:
        h2h, tot = parse_one(bm)
        if bm.get("key") == "pinnacle":
            pinn_h2h, pinn_tot = h2h, tot
        if h2h:
            all_h2h.append(h2h)
        if tot:
            all_tot.append(tot)

    if pinn_h2h and pinn_tot:
        return pinn_h2h, pinn_tot, "Pinnacle"

    final_h2h, final_tot, parts = pinn_h2h, pinn_tot, []
    if final_h2h:
        parts.append("Pinn 1X2")
    elif all_h2h:
        final_h2h = tuple(float(x) for x in np.median(np.asarray(all_h2h, dtype=float), axis=0))
        parts.append("EU 1X2")

    if final_tot:
        parts.append("Pinn O/U")
    elif all_tot:
        pts = [t[0] for t in all_tot]
        target_pt = min(set(pts), key=lambda p: (abs(p - 2.5), -pts.count(p)))
        matching = [t for t in all_tot if abs(t[0] - target_pt) < 1e-6]
        final_tot = (
            target_pt,
            float(np.median([t[1] for t in matching])),
            float(np.median([t[2] for t in matching])),
        )
        parts.append("EU O/U")

    if final_h2h and final_tot:
        return final_h2h, final_tot, " / ".join(parts)
    return None, None, None


def fetch_upcoming_fixtures_and_odds(
    league_name: str,
    api_key: str,
    team_stats: dict,
    days_ahead: int = 7,
) -> tuple[list[dict], dict]:
    """
    Fetch upcoming fixtures and EU sharp odds (Pinnacle priority).
    Costs 2 credits per league (regions=eu, markets=h2h,totals).
    """
    meta = {"remaining": None, "used": None, "last_cost": None, "error": None}
    if not api_key:
        meta["error"] = "No ODDS_API_KEY configured."
        return [], meta

    sport_key = LEAGUE_CONFIG[league_name]["odds_key"]
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key.strip(),
        "regions": "eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        meta["remaining"] = resp.headers.get("x-requests-remaining")
        meta["used"] = resp.headers.get("x-requests-used")
        meta["last_cost"] = resp.headers.get("x-requests-last")
        if resp.status_code != 200:
            meta["error"] = f"Odds API error {resp.status_code}: {resp.text[:160]}"
            return [], meta
        events = resp.json()
    except Exception as e:
        meta["error"] = f"Odds API request failed: {e}"
        return [], meta

    now_utc = datetime.now(timezone.utc)
    min_utc = now_utc - timedelta(hours=3)
    cutoff_utc = now_utc + timedelta(days=days_ahead)
    known_teams = list(team_stats.get(league_name, {}).keys())

    parsed = []
    for ev in events:
        comm_str = ev.get("commence_time")
        if not comm_str:
            continue
        comm_utc = pd.to_datetime(comm_str, utc=True).to_pydatetime()
        if comm_utc < min_utc or comm_utc > cutoff_utc:
            continue

        raw_h = ev.get("home_team", "")
        raw_a = ev.get("away_team", "")
        h2h, tot, src = _extract_eu_prices(ev.get("bookmakers", []), raw_h, raw_a)
        if not h2h or not tot:
            continue

        h_norm, h_ok = normalize_team_name(raw_h, known_teams)
        a_norm, a_ok = normalize_team_name(raw_a, known_teams)
        comm_hkt = comm_utc.astimezone(HKT_TZ)

        parsed.append({
            "event_id": ev.get("id", f"{league_name}_{h_norm}_{a_norm}_{comm_hkt.strftime('%Y%m%d')}"),
            "kickoff_hkt": comm_hkt.strftime("%Y-%m-%d %H:%M"),
            "match_date": comm_hkt.strftime("%Y-%m-%d"),
            "league": league_name,
            "home_team": h_norm,
            "away_team": a_norm,
            "stats_matched": bool(h_ok and a_ok),
            "odds_source": src,
            "odds_h": round(h2h[0], 3),
            "odds_d": round(h2h[1], 3),
            "odds_a": round(h2h[2], 3),
            "goal_line": float(tot[0]),
            "odds_o": round(tot[1], 3),
            "odds_u": round(tot[2], 3),
        })

    parsed.sort(key=lambda x: x["kickoff_hkt"])
    return parsed, meta


# ============================================================
# 8. Event Corner Odds (Auto Model Book) & HKJC Corner Fetch (Beta)
# ============================================================

HKJC_GQL_URL = "https://info.cld.hkjc.com/graphql/base/"

# Verbatim minified queries matching HKJC's server-side query whitelist. Do NOT reformat whitespace.
HKJC_ALL_MATCH_LIST_QUERY = "query allMatchList{timeOffset{fb}matches:matchList{id frontEndId matchDate kickOffTime status updateAt sequence esIndicatorEnabled homeTeam{id name_en name_ch}awayTeam{id name_en name_ch}tournament{id frontEndId nameProfileId sequence isInteractiveServiceAvailable code name_en name_ch}isInteractiveServiceAvailable inplayDelay venue{code name_en name_ch}tvChannels{code name_en name_ch}liveEvents{id code}featureStartTime featureMatchSequence poolInfo{normalPools inplayPools sellingPools ntsInfo entInfo definedPools ngsInfo{str name_en name_ch instNo}agsInfo{str name_en name_ch}}runningResult{homeScore awayScore corner homeCorner awayCorner}runningResultExtra{homeScore awayScore corner homeCorner awayCorner}adminOperation{remark{typ}}}}"

HKJC_CHL_QUERY = "query matchList($startIndex:Int$endIndex:Int$startDate:String$endDate:String$matchIds:[String]$tournIds:[String]$fbOddsTypes:[FBOddsType]!$fbOddsTypesM:[FBOddsType]!$inplayOnly:Boolean$featuredMatchesOnly:Boolean$frontEndIds:[String]$earlySettlementOnly:Boolean$showAllMatch:Boolean){matches(startIndex:$startIndex endIndex:$endIndex startDate:$startDate endDate:$endDate matchIds:$matchIds tournIds:$tournIds fbOddsTypes:$fbOddsTypesM inplayOnly:$inplayOnly featuredMatchesOnly:$featuredMatchesOnly frontEndIds:$frontEndIds earlySettlementOnly:$earlySettlementOnly showAllMatch:$showAllMatch){id frontEndId matchDate kickOffTime status updateAt sequence esIndicatorEnabled homeTeam{id name_en name_ch}awayTeam{id name_en name_ch}tournament{id frontEndId nameProfileId isInteractiveServiceAvailable code name_en name_ch}isInteractiveServiceAvailable inplayDelay venue{code name_en name_ch}tvChannels{code name_en name_ch}liveEvents{id code}featureStartTime featureMatchSequence poolInfo{normalPools inplayPools sellingPools ntsInfo entInfo definedPools ngsInfo{str name_en name_ch instNo}agsInfo{str name_en name_ch}}runningResult{homeScore awayScore corner homeCorner awayCorner}runningResultExtra{homeScore awayScore corner homeCorner awayCorner}adminOperation{remark{typ}}foPools(fbOddsTypes:$fbOddsTypes){id status oddsType instNo inplay name_ch name_en updateAt expectedSuspendDateTime lines{lineId status condition main combinations{combId str status offerEarlySettlement currentOdds selections{selId str name_ch name_en}}}}}}"


def _build_hkjc_variables(match_ids: list[str], start_index: int = 1, end_index: int = 25) -> dict:
    return {
        "startIndex": start_index,
        "endIndex": end_index,
        "startDate": None,
        "endDate": None,
        "matchIds": match_ids,
        "tournIds": None,
        "fbOddsTypes": ["CHL"],
        "fbOddsTypesM": ["CHL"],
        "inplayOnly": None,
        "featuredMatchesOnly": False,
        "frontEndIds": [],
        "earlySettlementOnly": False,
        "showAllMatch": False,
    }


def _parse_hkjc_line_condition(cond) -> float | None:
    if cond is None:
        return None
    text = str(cond).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    parts = [p.strip() for p in re.split(r"[/,]", text) if p.strip()]
    if len(parts) == 2:
        try:
            return 0.5 * (float(parts[0]) + float(parts[1]))
        except ValueError:
            return None
    return None


def _extract_hkjc_combo_side(combo: dict) -> str | None:
    candidates = [combo.get("str"), combo.get("name"), combo.get("selId")]
    sels = combo.get("selections")
    if isinstance(sels, list):
        for sel in sels:
            if isinstance(sel, dict):
                candidates.extend([sel.get("str"), sel.get("name_en"), sel.get("selId")])

    for raw in candidates:
        if raw is None:
            continue
        tok = str(raw).strip().upper()
        if tok in ("H", "HI", "HIGH", "O", "OVER"):
            return "H"
        if tok in ("L", "LO", "LOW", "U", "UNDER"):
            return "L"
    return None


def _parse_hkjc_matches(matches: list[dict], known_teams=None) -> list[dict]:
    parsed = []
    for m in matches:
        raw_h = str((m.get("homeTeam") or {}).get("name_en", "")).strip()
        raw_a = str((m.get("awayTeam") or {}).get("name_en", "")).strip()
        if not raw_h or not raw_a:
            continue

        h_norm, h_ok = normalize_team_name(raw_h, known_teams)
        a_norm, a_ok = normalize_team_name(raw_a, known_teams)
        tourn_obj = m.get("tournament") or {}
        tourn = str(tourn_obj.get("name_en", "")).strip()
        tourn_code = str(tourn_obj.get("code", "")).strip()

        chl_pools = [p for p in (m.get("foPools") or []) if p.get("oddsType") == "CHL"]
        if not chl_pools:
            continue
        chl_pools.sort(key=lambda p: (
            str(p.get("status", "")).upper() != "SELLINGSTARTED",
            str(p.get("status", "")).upper() == "SUSPENDED",
        ))

        picked = False
        for pool in chl_pools:
            lines = pool.get("lines") or []
            if not lines:
                continue
            ordered_lines = sorted(
                lines,
                key=lambda ln: (
                    not (ln.get("main") is True or str(ln.get("main", "")).lower() == "true"),
                    str(ln.get("status", "")).upper() != "AVAILABLE",
                    str(ln.get("status", "")).upper() == "SUSPENDED",
                ),
            )
            for line in ordered_lines:
                cond_val = _parse_hkjc_line_condition(line.get("condition"))
                if cond_val is None:
                    continue
                odds_map = {}
                for combo in (line.get("combinations") or []):
                    if str(combo.get("status", "AVAILABLE")).upper() == "SUSPENDED":
                        continue
                    side = _extract_hkjc_combo_side(combo)
                    cur = combo.get("currentOdds")
                    if side and cur is not None:
                        try:
                            ov = float(cur)
                            if ov > 1.0:
                                odds_map[side] = ov
                        except (TypeError, ValueError):
                            pass
                if "H" in odds_map or "L" in odds_map:
                    rr = m.get("runningResult") or {}
                    st_up = str(m.get("status", "")).upper()
                    parsed.append({
                        "match_id": m.get("id"),
                        "match_status": m.get("status"),
                        "is_inplay": st_up != "PREEVENT",
                        "running_corners": _to_opt_int(rr.get("corner")),
                        "running_home_corners": _to_opt_int(rr.get("homeCorner")),
                        "running_away_corners": _to_opt_int(rr.get("awayCorner")),
                        "running_home_score": _to_opt_int(rr.get("homeScore")),
                        "running_away_score": _to_opt_int(rr.get("awayScore")),
                        "tourn_code": tourn_code,
                        "tournament": tourn,
                        "kickoff_time": m.get("kickOffTime"),
                        "raw_home": raw_h,
                        "raw_away": raw_a,
                        "home": h_norm,
                        "away": a_norm,
                        "matched": bool(h_ok and a_ok),
                        "hkjc_line": float(cond_val),
                        "hkjc_over": odds_map.get("H"),
                        "hkjc_under": odds_map.get("L"),
                    })
                    picked = True
                    break
            if picked:
                break
    return parsed


def fetch_hkjc_corners_beta(
    known_teams=None,
    custom_query: str | None = None,
    batch_size: int = 20,
    preevent_only: bool = False,
) -> tuple[list[dict], str]:
    """
    2-step HKJC Corner Hi/Lo (CHL) fetcher via info.cld.hkjc.com/graphql/base/:
      1. Call verbatim `allMatchList` to collect match IDs offering CHL pools.
      2. Batch those `matchIds` into verbatim `matchList` (CHL) to pull main High/Low odds.
    """
    detail_query = (custom_query or "").strip() or HKJC_CHL_QUERY
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Origin": "https://bet.hkjc.com",
        "Referer": "https://bet.hkjc.com/",
    }

    def _post_gql(op_name: str, query_str: str, variables: dict):
        r = requests.post(
            HKJC_GQL_URL,
            json={"operationName": op_name, "variables": variables, "query": query_str},
            headers=headers,
            timeout=15,
        )
        if r.status_code == 403:
            return None, "Blocked by HKJC WAF (HTTP 403) — likely US cloud server IP geo-block."
        if r.status_code == 400:
            err_msg = ""
            try:
                errs = r.json().get("errors") or []
                if errs:
                    err_msg = f"{errs[0].get('message', '').strip()} ({len(errs)} error(s))"
            except Exception:
                err_msg = r.text[:180].strip()
            return None, f"HKJC GraphQL query rejected (HTTP 400{': ' + err_msg if err_msg else ''})."
        if r.status_code != 200:
            return None, f"HKJC returned HTTP {r.status_code}: {r.text[:160]}"
        data = r.json()
        if data.get("errors"):
            first_msg = str(data["errors"][0].get("message", "Unknown error"))
            return None, f"HKJC GraphQL error ({op_name}): {first_msg}"
        return data.get("data") or {}, None

    try:
        root_a, err_a = _post_gql("allMatchList", HKJC_ALL_MATCH_LIST_QUERY, {})
        if err_a:
            return [], err_a

        all_listed = root_a.get("matches") or []
        chl_ids = []
        finished_statuses = {"COMPLETED", "FULLTIME", "CLOSED", "CANCELLED", "CANCELED", "POSTPONED", "VOID", "ABANDONED"}
        for m in all_listed:
            st_up = str(m.get("status", "")).upper()
            if st_up in finished_statuses:
                continue
            if preevent_only and st_up != "PREEVENT":
                continue
            pi = m.get("poolInfo") or {}
            pools = set(
                (pi.get("definedPools") or [])
                + (pi.get("sellingPools") or [])
                + (pi.get("inplayPools") or [])
            )
            if "CHL" in pools and m.get("id"):
                chl_ids.append(str(m["id"]))

        if not chl_ids:
            return [], f"HKJC connected ({len(all_listed)} matches), but 0 upcoming matches currently list CHL pools."

        detailed_matches = []
        for i in range(0, len(chl_ids), batch_size):
            batch = chl_ids[i : i + batch_size]
            root_b, err_b = _post_gql(
                "matchList",
                detail_query,
                _build_hkjc_variables(match_ids=batch, start_index=1, end_index=25),
            )
            if err_b:
                return [], err_b
            detailed_matches.extend(root_b.get("matches") or [])

        parsed = _parse_hkjc_matches(detailed_matches, known_teams=known_teams)
        return parsed, f"Fetched {len(parsed)} HKJC Corner Hi/Lo line(s) from {len(chl_ids)} CHL match(es)."
    except Exception as e:
        return [], f"HKJC connection failed: {type(e).__name__}: {e}"


def fetch_event_corners_odds(
    league_name: str,
    event_id: str,
    api_key: str,
    regions: str = "eu",
) -> tuple[dict | None, dict]:
    """
    Fetch alternate_totals_corners for one event via The Odds API v4.
    Costs 1 credit per region. Prioritizes Pinnacle; falls back to regional median per line.
    """
    meta = {"remaining": None, "used": None, "last_cost": None, "error": None}
    if not api_key:
        meta["error"] = "No ODDS_API_KEY configured."
        return None, meta
    if league_name not in LEAGUE_CONFIG or not event_id:
        meta["error"] = "Invalid league or event_id."
        return None, meta

    sport_key = LEAGUE_CONFIG[league_name]["odds_key"]
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/events/{event_id}/odds"
    params = {
        "apiKey": api_key.strip(),
        "regions": regions,
        "markets": "alternate_totals_corners",
        "oddsFormat": "decimal",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        meta["remaining"] = resp.headers.get("x-requests-remaining")
        meta["used"] = resp.headers.get("x-requests-used")
        meta["last_cost"] = resp.headers.get("x-requests-last")
        if resp.status_code != 200:
            meta["error"] = f"Odds API corners error {resp.status_code}: {resp.text[:160]}"
            return None, meta
        payload = resp.json()
    except Exception as e:
        meta["error"] = f"Odds API corners request failed: {e}"
        return None, meta

    bookmakers = payload.get("bookmakers") or []
    pinn_lines = {}
    all_lines = {}

    for bm in bookmakers:
        bm_key = str(bm.get("key", "")).lower()
        for mkt in (bm.get("markets") or []):
            if mkt.get("key") != "alternate_totals_corners":
                continue
            by_pt = {}
            for oc in (mkt.get("outcomes") or []):
                nm = str(oc.get("name", "")).strip().lower()
                pt = oc.get("point")
                pr = oc.get("price")
                if pt is None or pr is None:
                    continue
                try:
                    pt_f = float(pt)
                    pr_f = float(pr)
                except (TypeError, ValueError):
                    continue
                if pr_f <= 1.0 or nm not in ("over", "under"):
                    continue
                by_pt.setdefault(pt_f, {})[nm] = pr_f

            for pt_f, side_d in by_pt.items():
                if "over" in side_d and "under" in side_d:
                    if bm_key == "pinnacle":
                        pinn_lines[pt_f] = {
                            "over": round(side_d["over"], 3),
                            "under": round(side_d["under"], 3),
                            "source": "Pinnacle",
                        }
                    bucket = all_lines.setdefault(pt_f, {"over": [], "under": []})
                    bucket["over"].append(side_d["over"])
                    bucket["under"].append(side_d["under"])

    if not pinn_lines and not all_lines:
        return None, meta

    merged = {}
    for pt_f in sorted(set(pinn_lines.keys()).union(all_lines.keys())):
        if pt_f in pinn_lines:
            merged[pt_f] = pinn_lines[pt_f]
        else:
            merged[pt_f] = {
                "over": round(float(np.median(all_lines[pt_f]["over"])), 3),
                "under": round(float(np.median(all_lines[pt_f]["under"])), 3),
                "source": f"{regions.upper()} Median",
            }

    overall_src = "Pinnacle" if (pinn_lines and len(pinn_lines) == len(merged)) else (
        "Pinnacle + Median" if pinn_lines else f"{regions.upper()} Median"
    )
    return {"lines": merged, "source": overall_src}, meta


def pick_best_corner_play(
    mu_total: float,
    kappa: float,
    lines_dict: dict,
    min_ev_threshold: float = 3.0,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
    min_line: float = 7.5,
    max_line: float = 13.5,
    max_line_dist: float = 1.5,
    min_model_prob: float = 0.40,
    max_model_prob: float = 0.65,
    half_lines_only: bool = True,
) -> dict | None:
    """
    Evaluate liquid main corner O/U lines within |line - mu_total| <= max_line_dist
    and return the single best +EV play ranked by Quarter-Kelly fraction (prevents tail-line Winner's Curse).
    Defaults to `half_lines_only=True` (.5 lines only, no 9.0/10.0/11.0 integer push lines) to match HKJC's board.
    """
    best = None
    min_p = float(min_model_prob) / 100.0 if min_model_prob > 1.0 else float(min_model_prob)
    eff_min_p = max(0.0, min_p)
    max_p = float(max_model_prob) / 100.0 if max_model_prob > 1.0 else float(max_model_prob)

    for line_val, info in sorted(lines_dict.items()):
        ln = float(line_val)
        if half_lines_only and abs((ln - 0.5) - round(ln - 0.5)) > 1e-6:
            continue
        if ln < min_line or ln > max_line or abs(ln - mu_total) > max_line_dist:
            continue
        p_o, p_u, p_push = PolyUNegBinCornerModel.prob_ou(mu_total, kappa, ln)
        for side, prob, odds in (
            ("Over", p_o, float(info["over"])),
            ("Under", p_u, float(info["under"])),
        ):
            if odds <= 1.01 or prob < eff_min_p or prob > max_p:
                continue
            ev_pct = calculate_ev(prob, odds, p_push)
            staking = calculate_staking(
                prob,
                odds,
                ev_pct,
                push_prob=p_push,
                flat_unit=flat_unit,
                bankroll=bankroll,
                sizing_mode=sizing_mode,
                min_ev_threshold=min_ev_threshold,
            )
            if not staking["is_play"]:
                continue
            cand = {
                "bet_side": side,
                "line": ln,
                "odds": odds,
                "model_prob": round(prob * 100.0, 1),
                "model_ev_pct": round(ev_pct, 2),
                "confidence_tier": staking["confidence_tier"],
                "kelly_pct": staking["kelly_pct"],
                "flat_stake": staking["flat_stake"],
                "conf_stake": staking["conf_stake"],
                "source": info.get("source", "EU Market"),
                "_sort_key": (staking["kelly_pct"], ev_pct, -abs(ln - mu_total)),
            }
            if best is None or cand["_sort_key"] > best["_sort_key"]:
                best = cand

    if best is not None:
        best.pop("_sort_key", None)
    return best
