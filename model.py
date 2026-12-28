import difflib
import io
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
    "EPL": {"fd_code": "E0", "odds_key": "soccer_epl"},
    "La Liga": {"fd_code": "SP1", "odds_key": "soccer_spain_la_liga"},
    "Serie A": {"fd_code": "I1", "odds_key": "soccer_italy_serie_a"},
    "Bundesliga": {"fd_code": "D1", "odds_key": "soccer_germany_bundesliga"},
    "Ligue 1": {"fd_code": "F1", "odds_key": "soccer_france_ligue_one"},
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
    # La Liga
    "atletico madrid": "Ath Madrid",
    "atletico de madrid": "Ath Madrid",
    "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao",
    "real betis": "Betis",
    "real sociedad": "Sociedad",
    "celta vigo": "Celta",
    "rc celta": "Celta",
    "deportivo alaves": "Alaves",
    "alaves": "Alaves",
    "espanyol": "Espanol",
    "rcd espanyol": "Espanol",
    "rcd mallorca": "Mallorca",
    "rayo vallecano": "Vallecano",
    "ca osasuna": "Osasuna",
    "ud las palmas": "Las Palmas",
    "cd leganes": "Leganes",
    "real valladolid": "Valladolid",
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
    # Bundesliga
    "bayern munich": "Bayern Munich",
    "fc bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund",
    "bayer leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt",
    "borussia monchengladbach": "M'gladbach",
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
    "fc cologne": "FC Koln",
    "hamburger sv": "Hamburg",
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
    """Reverse-engineer implied Total Goals (TG) and Home Supremacy (SUP)."""
    p_H, p_D, p_A = devig_shin(had_odds)
    p_O, p_L = devig_multiplicative(ou_odds)

    c1 = np.floor(goal_line * 2.0) / 2.0
    c2 = np.ceil(goal_line * 2.0) / 2.0

    # Warm start near true solution for fast convergence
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
# 2. League Target Encoding (Pre-Training Window Only)
# ============================================================

def mle_nb_kappa(y, kappa_cap=150.0) -> float:
    y = np.asarray(y, dtype=float)
    mu = y.mean()
    if len(y) < 5 or mu <= 0 or y.var(ddof=1) <= mu:
        return kappa_cap

    def neg_ll(log_k):
        k = np.exp(log_k)
        ll = (
            gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            + k * (np.log(k) - np.log(mu + k))
            + y * (np.log(mu) - np.log(mu + k))
        )
        return -ll.sum()

    res = minimize_scalar(neg_ll, bounds=(np.log(0.5), np.log(kappa_cap)), method="bounded")
    return float(np.exp(res.x))


class LeagueTargetEncoder:
    def __init__(self, m_mean=50.0, m_shape=100.0):
        self.m_mean = m_mean
        self.m_shape = m_shape

    def fit(self, pretrain_df, league_col="league", target_col="total_corners"):
        y_all = pretrain_df[target_col].to_numpy(dtype=float)
        self.global_log_mean_ = float(np.log(max(y_all.mean(), 1e-3)))
        self.global_log_kappa_ = float(np.log(mle_nb_kappa(y_all)))
        self.mean_map_ = {}
        self.shape_map_ = {}

        for lg, grp in pretrain_df.groupby(league_col):
            y_k = grp[target_col].to_numpy(dtype=float)
            n_k = len(y_k)
            lm = np.log(max(y_k.mean(), 1e-3))
            lk = np.log(mle_nb_kappa(y_k))
            self.mean_map_[lg] = (n_k * lm + self.m_mean * self.global_log_mean_) / (n_k + self.m_mean)
            self.shape_map_[lg] = (n_k * lk + self.m_shape * self.global_log_kappa_) / (n_k + self.m_shape)
        return self

    def transform(self, df, league_col="league"):
        out = df.copy()
        out["enc_league_mean"] = out[league_col].map(self.mean_map_).fillna(self.global_log_mean_)
        out["enc_league_shape"] = out[league_col].map(self.shape_map_).fillna(self.global_log_kappa_)
        return out


# ============================================================
# 3. PolyU L2-Regularized Negative Binomial + Shape Regression
# ============================================================

class PolyUNegBinCornerModel:
    def __init__(self, l2_reg=1e-2):
        self.l2_reg = l2_reg
        self.mean_features = [
            "log_TG",
            "log_abs_SUP",
            "enc_league_mean",
            "log_home_for",
            "log_home_ag",
            "log_away_for",
            "log_away_ag",
        ]
        self.shape_features = ["enc_league_shape"]

    def _build_matrices(self, df):
        work = df.copy()
        work["log_TG"] = np.log(np.clip(work["TG"], 0.1, None))
        work["log_abs_SUP"] = np.log(np.abs(work["SUP"]) + 0.01)
        work["log_home_for"] = np.log(np.clip(work["home_for"], 0.0, None) + 0.01)
        work["log_home_ag"] = np.log(np.clip(work["home_ag"], 0.0, None) + 0.01)
        work["log_away_for"] = np.log(np.clip(work["away_for"], 0.0, None) + 0.01)
        work["log_away_ag"] = np.log(np.clip(work["away_ag"], 0.0, None) + 0.01)
        X_m = np.column_stack([np.ones(len(work)), work[self.mean_features].to_numpy(dtype=float)])
        X_s = np.column_stack([np.ones(len(work)), work[self.shape_features].to_numpy(dtype=float)])
        return X_m, X_s

    def fit(self, train_df, target_col="total_corners"):
        X_m, X_s = self._build_matrices(train_df)
        y = train_df[target_col].to_numpy(dtype=float)
        p_m, p_s = X_m.shape[1], X_s.shape[1]

        init_beta = np.zeros(p_m)
        init_beta[0] = np.log(max(y.mean(), 1.0))
        init_alpha = np.zeros(p_s)
        init_alpha[0] = np.log(50.0)
        theta0 = np.concatenate([init_beta, init_alpha])

        def neg_log_posterior(theta):
            beta, alpha = theta[:p_m], theta[p_m:]
            lam = np.exp(np.clip(X_m @ beta, -4.0, 4.5))
            kap = np.exp(np.clip(X_s @ alpha, -3.0, 7.0))
            ll = (
                gammaln(y + kap) - gammaln(kap) - gammaln(y + 1.0)
                + kap * (np.log(kap) - np.log(lam + kap))
                + y * (np.log(lam) - np.log(lam + kap))
            )
            penalty = 0.5 * self.l2_reg * (np.sum(beta[1:] ** 2) + np.sum(alpha[1:] ** 2))
            return -ll.sum() + penalty

        res = minimize(neg_log_posterior, theta0, method="L-BFGS-B", options={"maxiter": 250})
        if not np.all(np.isfinite(res.x)):
            raise RuntimeError(f"Optimization failed: {res.message}")

        self.beta_ = res.x[:p_m]
        self.alpha_ = res.x[p_m:]
        return self

    def predict_params(self, df):
        X_m, X_s = self._build_matrices(df)
        lam = np.exp(np.clip(X_m @ self.beta_, -4.0, 4.5))
        kap = np.exp(np.clip(X_s @ self.alpha_, -3.0, 7.0))
        vmr = 1.0 + lam / kap
        return lam, kap, vmr

    @staticmethod
    def prob_ou(lam: float, kap: float, corner_line: float) -> tuple[float, float, float]:
        """Return (p_over, p_under, p_push) for any half or whole line."""
        p_scipy = kap / (lam + kap)
        if abs(float(corner_line) - round(float(corner_line))) < 1e-6:
            c = int(round(float(corner_line)))
            p_under = float(nbinom.cdf(c - 1, kap, p_scipy)) if c > 0 else 0.0
            p_push = float(nbinom.pmf(c, kap, p_scipy))
            p_over = max(0.0, float(1.0 - p_under - p_push))
            return p_over, p_under, p_push
        c_floor = int(np.floor(float(corner_line)))
        p_under = float(nbinom.cdf(c_floor, kap, p_scipy))
        p_over = max(0.0, float(1.0 - p_under))
        return p_over, p_under, 0.0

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

    def predict_fixture(self, encoder, league, tg, sup, home_for, home_ag, away_for, away_ag) -> dict:
        row = encoder.transform(pd.DataFrame([{
            "league": league,
            "TG": float(tg),
            "SUP": float(sup),
            "home_for": float(home_for),
            "home_ag": float(home_ag),
            "away_for": float(away_for),
            "away_ag": float(away_ag),
        }]))
        lam, kap, vmr = self.predict_params(row)
        lam, kap, vmr = float(lam[0]), float(kap[0]), float(vmr[0])

        # Approximate home/away split for display
        h_strength = max(0.5, 0.5 * (float(home_for) + float(away_ag)))
        a_strength = max(0.5, 0.5 * (float(away_for) + float(home_ag)))
        base_share = h_strength / (h_strength + a_strength)
        h_share = float(np.clip(base_share + 0.05 * float(sup), 0.25, 0.78))

        return {
            "mu_total": lam,
            "mu_home": lam * h_share,
            "mu_away": lam * (1.0 - h_share),
            "kappa": kap,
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
    full_kelly = max(0.0, (model_prob * b - p_loss) / b) if is_play else 0.0
    q_kelly_pct = min(full_kelly * 0.25, 0.05)  # Quarter-Kelly capped at 5% bankroll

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
    """Grade Win / Loss / Push and compute both Even and Confidence P/L."""
    if bet_side == "Over":
        if actual_total_corners > line:
            status = "Win"
        elif actual_total_corners < line:
            status = "Loss"
        else:
            status = "Push"
    else:
        if actual_total_corners < line:
            status = "Win"
        elif actual_total_corners > line:
            status = "Loss"
        else:
            status = "Push"

    if status == "Win":
        flat_pnl = round(flat_stake * (odds - 1.0), 2) if flat_stake else 0.0
        conf_pnl = round(conf_stake * (odds - 1.0), 2) if conf_stake else 0.0
    elif status == "Loss":
        flat_pnl = round(-flat_stake, 2) if flat_stake else 0.0
        conf_pnl = round(-conf_stake, 2) if conf_stake else 0.0
    else:
        flat_pnl = 0.0
        conf_pnl = 0.0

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

    combined = pd.concat(frames, ignore_index=True).sort_values("Date").reset_index(drop=True)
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
    return pd.concat(dfs, ignore_index=True).sort_values("Date").reset_index(drop=True)


def add_rolling_team_features(df, window=10, venue_window=8, venue_shrink=3.0, min_prior=3):
    """
    Leak-free venue-shrunk rolling averages for corners WON/CONCEDED,
    plus last-10 corner-driver profiles (shots, blocked+off-target, HT 0-0, no-goal).
    """
    work = df.sort_values("Date").reset_index(drop=True).copy()
    work["match_idx"] = np.arange(len(work))

    home_app = work[["match_idx", "Date", "league", "HomeTeam", "HC", "AC", "HS", "HST", "HTHG", "HTAG", "FTHG"]].rename(
        columns={"HomeTeam": "team", "HC": "c_for", "AC": "c_ag", "HS": "s_for", "HST": "sot_for", "FTHG": "g_for"}
    )
    home_app["side"] = "H"

    away_app = work[["match_idx", "Date", "league", "AwayTeam", "AC", "HC", "AS", "AST", "HTHG", "HTAG", "FTAG"]].rename(
        columns={"AwayTeam": "team", "AC": "c_for", "HC": "c_ag", "AS": "s_for", "AST": "sot_for", "FTAG": "g_for"}
    )
    away_app["side"] = "A"

    long_df = pd.concat([home_app, away_app], ignore_index=True)
    long_df = long_df.sort_values(["Date", "match_idx"]).reset_index(drop=True)

    # Strictly prior overall rolling
    grp = long_df.groupby("team")
    long_df["ov_for"] = grp["c_for"].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["ov_ag"] = grp["c_ag"].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["prior_games"] = grp.cumcount()

    # Strictly prior venue rolling
    vgrp = long_df.groupby(["team", "side"])
    long_df["v_for"] = vgrp["c_for"].transform(lambda s: s.shift(1).rolling(venue_window, min_periods=1).mean())
    long_df["v_ag"] = vgrp["c_ag"].transform(lambda s: s.shift(1).rolling(venue_window, min_periods=1).mean())
    v_n = vgrp.cumcount().clip(upper=venue_window).astype(float)

    long_df["eff_for"] = (v_n * long_df["v_for"].fillna(long_df["ov_for"]) + venue_shrink * long_df["ov_for"]) / (v_n + venue_shrink)
    long_df["eff_ag"] = (v_n * long_df["v_ag"].fillna(long_df["ov_ag"]) + venue_shrink * long_df["ov_ag"]) / (v_n + venue_shrink)

    h_feat = long_df[long_df["side"] == "H"][["match_idx", "eff_for", "eff_ag", "prior_games"]].rename(
        columns={"eff_for": "home_for", "eff_ag": "home_ag", "prior_games": "home_prior"}
    )
    a_feat = long_df[long_df["side"] == "A"][["match_idx", "eff_for", "eff_ag", "prior_games"]].rename(
        columns={"eff_for": "away_for", "eff_ag": "away_ag", "prior_games": "away_prior"}
    )

    work = work.merge(h_feat, on="match_idx", how="left").merge(a_feat, on="match_idx", how="left")

    # Latest team profile (including most recent completed match) for upcoming predictions
    team_stats = {}
    league_defaults = {}
    for lg, lg_grp in long_df.groupby("league"):
        h_lg = lg_grp[lg_grp["side"] == "H"]
        a_lg = lg_grp[lg_grp["side"] == "A"]
        league_defaults[lg] = {
            "home_for": round(float(h_lg["c_for"].mean()), 2),
            "home_ag": round(float(h_lg["c_ag"].mean()), 2),
            "away_for": round(float(a_lg["c_for"].mean()), 2),
            "away_ag": round(float(a_lg["c_ag"].mean()), 2),
        }

        lg_dict = {}
        for tm, tgrp in lg_grp.groupby("team"):
            tail_all = tgrp.tail(window)
            ov_f = float(tail_all["c_for"].mean())
            ov_a = float(tail_all["c_ag"].mean())

            h_sub = tgrp[tgrp["side"] == "H"].tail(venue_window)
            a_sub = tgrp[tgrp["side"] == "A"].tail(venue_window)
            nh, na = float(len(h_sub)), float(len(a_sub))

            hf = (nh * float(h_sub["c_for"].mean()) + venue_shrink * ov_f) / (nh + venue_shrink) if nh > 0 else ov_f
            ha = (nh * float(h_sub["c_ag"].mean()) + venue_shrink * ov_a) / (nh + venue_shrink) if nh > 0 else ov_a
            af = (na * float(a_sub["c_for"].mean()) + venue_shrink * ov_f) / (na + venue_shrink) if na > 0 else ov_f
            aa = (na * float(a_sub["c_ag"].mean()) + venue_shrink * ov_a) / (na + venue_shrink) if na > 0 else ov_a

            s_for = tail_all["s_for"].to_numpy(dtype=float)
            sot_for = tail_all["sot_for"].to_numpy(dtype=float)
            off_blk = s_for - sot_for
            ht_00 = (tail_all["HTHG"] == 0) & (tail_all["HTAG"] == 0)
            no_g = tail_all["g_for"] == 0

            lg_dict[tm] = {
                "home_for": round(hf, 2),
                "home_ag": round(ha, 2),
                "away_for": round(af, 2),
                "away_ag": round(aa, 2),
                "avg_corners_for": round(ov_f, 2),
                "avg_corners_ag": round(ov_a, 2),
                "avg_shots_for": round(float(np.nanmean(s_for)), 1) if not np.all(np.isnan(s_for)) else np.nan,
                "avg_blocked_off_shots": round(float(np.nanmean(off_blk)), 1) if not np.all(np.isnan(off_blk)) else np.nan,
                "ht_0_0_rate": float(np.nanmean(ht_00)) if tail_all["HTHG"].notna().any() else np.nan,
                "no_goal_rate": float(np.nanmean(no_g)) if tail_all["g_for"].notna().any() else np.nan,
                "games": int(len(tgrp)),
            }
        team_stats[lg] = lg_dict

    filtered = work[(work["home_prior"] >= min_prior) & (work["away_prior"] >= min_prior)].copy()
    return filtered.reset_index(drop=True), team_stats, league_defaults


def get_team_venue_stats(team_stats, league_defaults, league, team, side="H"):
    """Return (corners_for, corners_conceded, matched_bool, canonical_name)."""
    lg_map = team_stats.get(league, {})
    canonical, matched = normalize_team_name(team, lg_map.keys())
    if matched and canonical in lg_map:
        st_rec = lg_map[canonical]
        if side == "H":
            return st_rec["home_for"], st_rec["home_ag"], True, canonical
        return st_rec["away_for"], st_rec["away_ag"], True, canonical

    fb = league_defaults.get(league, {"home_for": 5.4, "home_ag": 4.4, "away_for": 4.4, "away_ag": 5.4})
    if side == "H":
        return fb["home_for"], fb["home_ag"], False, canonical
    return fb["away_for"], fb["away_ag"], False, canonical


def _evaluate_split(
    model: PolyUNegBinCornerModel,
    enc_df: pd.DataFrame,
    split_name: str,
    lines=(8.5, 9.5, 10.5, 11.5),
):
    """Score a Train or Holdout split across MAE, Bias, RMSE, and multi-line Brier/LogLoss."""
    lam, kap, _ = model.predict_params(enc_df)
    y = enc_df["total_corners"].to_numpy(dtype=float)
    base_mu = np.exp(enc_df["enc_league_mean"].to_numpy(dtype=float))

    err = lam - y  # positive = model over-predicts corners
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
        "actual_corners": y.astype(int),
        "pred_lambda": np.round(lam, 3),
        "pred_kappa": np.round(kap, 2),
        "base_league_mu": np.round(base_mu, 3),
        "error": np.round(err, 3),
    })

    line_rows = []
    brier_95 = np.nan
    logloss_95 = np.nan
    for ln in lines:
        y_over = (y > ln).astype(float)
        p_over = np.clip(np.array([model.prob_ou(l, k, ln)[0] for l, k in zip(lam, kap)]), 1e-6, 1.0 - 1e-6)
        brier = float(np.mean((y_over - p_over) ** 2))
        ll = float(-np.mean(y_over * np.log(p_over) + (1.0 - y_over) * np.log(1.0 - p_over)))
        col_key = f"p_over_{str(ln).replace('.', '_')}"
        pred_df[col_key] = np.round(p_over, 4)
        if abs(ln - 9.5) < 1e-6:
            brier_95, logloss_95 = brier, ll
        line_rows.append({
            "Split": split_name,
            "Line": ln,
            "Actual Over %": round(float(y_over.mean()) * 100.0, 1),
            "Avg Pred Over %": round(float(p_over.mean()) * 100.0, 1),
            "Brier Score": round(brier, 4),
            "Log Loss": round(ll, 4),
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
    }
    raw_metrics = {
        "mae_model": mae,
        "mae_baseline": base_mae,
        "brier_95": brier_95,
        "logloss_95": logloss_95,
    }
    return summary, line_rows, pred_df, raw_metrics


@st.cache_resource(show_spinner=False)
def train_polyu_bundle(_raw_df: pd.DataFrame, n_rows: int, max_date_str: str) -> dict:
    """Train leak-free PolyU Negative Binomial + Shape model across Big Five leagues."""
    df = _raw_df.sort_values("Date").reset_index(drop=True).copy()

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

    feat_df, team_stats, league_defaults = add_rolling_team_features(df, window=10, venue_window=8, min_prior=3)

    n = len(feat_df)
    i_pre = int(n * 0.30)
    i_trn = int(n * 0.80)

    pretrain_df = feat_df.iloc[:i_pre]
    train_df = feat_df.iloc[i_pre:i_trn]
    test_df = feat_df.iloc[i_trn:]

    encoder = LeagueTargetEncoder(m_mean=50.0, m_shape=100.0).fit(pretrain_df)
    train_enc = encoder.transform(train_df)
    test_enc = encoder.transform(test_df)

    model = PolyUNegBinCornerModel(l2_reg=1e-2).fit(train_enc)

    # Evaluate both Train (50%) and Holdout (20%) splits
    train_sum, train_lines, train_preds, _ = _evaluate_split(model, train_enc, "Train (50%)")
    test_sum, test_lines, test_preds, test_raw = _evaluate_split(model, test_enc, "Holdout (20%)")

    mae_model = test_raw["mae_model"]
    mae_base = test_raw["mae_baseline"]
    brier_95 = test_raw["brier_95"]
    logloss_95 = test_raw["logloss_95"]

    split_summary = pd.DataFrame([train_sum, test_sum])
    multiline_summary = pd.DataFrame(train_lines + test_lines)
    eval_predictions = pd.concat([train_preds, test_preds], ignore_index=True)

    # League-by-league Holdout breakdown (bias, MAE, O9.5 Log Loss)
    lg_ho_rows = []
    for lg, grp in test_preds.groupby("league"):
        y_g = grp["actual_corners"].to_numpy(dtype=float)
        lam_g = grp["pred_lambda"].to_numpy(dtype=float)
        base_g = grp["base_league_mu"].to_numpy(dtype=float)
        p95_g = np.clip(grp["p_over_9_5"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        y95_g = (y_g > 9.5).astype(float)
        lg_ho_rows.append({
            "League": lg,
            "Matches": len(grp),
            "Actual Avg": round(float(y_g.mean()), 2),
            "Pred Avg": round(float(lam_g.mean()), 2),
            "Mean Bias": round(float(np.mean(lam_g - y_g)), 3),
            "Model MAE": round(float(np.mean(np.abs(lam_g - y_g))), 3),
            "Base MAE": round(float(np.mean(np.abs(base_g - y_g))), 3),
            "O9.5 Log Loss": round(float(-np.mean(y95_g * np.log(p95_g) + (1.0 - y95_g) * np.log(1.0 - p95_g))), 4),
        })
    league_holdout_summary = pd.DataFrame(lg_ho_rows).sort_values("O9.5 Log Loss").reset_index(drop=True)

    # Holdout Over 9.5 calibration buckets
    cal_df = test_preds.copy()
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
    calibration_95 = pd.DataFrame(cal_rows)

    lg_rows = []
    league_info = {}
    for lg, grp in feat_df.groupby("league"):
        yc = grp["total_corners"].to_numpy(dtype=float)
        mu_k = float(yc.mean())
        vmr_k = float(yc.var(ddof=1) / mu_k) if mu_k > 0 else np.nan
        enc_kap = float(np.exp(encoder.shape_map_.get(lg, encoder.global_log_kappa_)))
        latest_lg_dt = grp["Date"].max().strftime("%Y-%m-%d")
        league_info[lg] = {
            "matches": len(yc),
            "avg_corners": mu_k,
            "vmr": vmr_k,
            "kappa": enc_kap,
            "latest_date": latest_lg_dt,
        }
        lg_rows.append({
            "League": lg,
            "Matches": len(yc),
            "Avg Corners": round(mu_k, 2),
            "Var/Mean (VMR)": round(vmr_k, 3),
            "Enc. Kappa": round(enc_kap, 1),
            "Latest Match": latest_lg_dt,
        })

    league_summary = pd.DataFrame(lg_rows).sort_values("Avg Corners", ascending=False).reset_index(drop=True)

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
        "team_stats": team_stats,
        "league_defaults": league_defaults,
        "league_info": league_info,
        "league_summary": league_summary,
        "season_summary": season_summary,
        "season_pivot": season_pivot,
        "split_summary": split_summary,
        "multiline_summary": multiline_summary,
        "league_holdout_summary": league_holdout_summary,
        "calibration_95": calibration_95,
        "eval_predictions": eval_predictions,
        "metrics": {
            "total_matches": n,
            "pre_n": len(pretrain_df),
            "train_n": len(train_df),
            "test_n": len(test_df),
            "mae_model": mae_model,
            "mae_baseline": mae_base,
            "brier_95": brier_95,
            "logloss_95": logloss_95,
            "date_min": feat_df["Date"].min().strftime("%Y-%m-%d"),
            "date_max": feat_df["Date"].max().strftime("%Y-%m-%d"),
            "pre_date_min": pretrain_df["Date"].min().strftime("%Y-%m-%d"),
            "pre_date_max": pretrain_df["Date"].max().strftime("%Y-%m-%d"),
            "train_date_min": train_df["Date"].min().strftime("%Y-%m-%d"),
            "train_date_max": train_df["Date"].max().strftime("%Y-%m-%d"),
            "test_date_min": test_df["Date"].min().strftime("%Y-%m-%d"),
            "test_date_max": test_df["Date"].max().strftime("%Y-%m-%d"),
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
    cutoff_utc = now_utc + timedelta(days=days_ahead)
    known_teams = list(team_stats.get(league_name, {}).keys())

    parsed = []
    for ev in events:
        comm_str = ev.get("commence_time")
        if not comm_str:
            continue
        comm_utc = pd.to_datetime(comm_str, utc=True).to_pydatetime()
        if comm_utc < now_utc or comm_utc > cutoff_utc:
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
    # Handle Asian split corner lines such as "9.5/10.0" or "9.5 / 10"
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
        # Note: on HKJC, pool.inplay=True means the pool supports in-play betting (even pre-match).
        # Prefer active SELLINGSTARTED pools and pre-event matches; do NOT reject pool.inplay=True.
        chl_pools.sort(key=lambda p: (
            str(p.get("status", "")).upper() != "SELLINGSTARTED",
            str(p.get("status", "")).upper() == "SUSPENDED",
        ))

        picked = False
        for pool in chl_pools:
            lines = pool.get("lines") or []
            if not lines:
                continue
            # Prefer main=True and AVAILABLE lines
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
                    parsed.append({
                        "match_id": m.get("id"),
                        "match_status": m.get("status"),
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
    preevent_only: bool = True,
) -> tuple[list[dict], str]:
    """
    2-step HKJC Corner Hi/Lo (CHL) fetcher via info.cld.hkjc.com/graphql/base/:
      1. Call verbatim `allMatchList` to collect match IDs offering CHL pools.
      2. Batch those `matchIds` into verbatim `matchList` (CHL) to pull main High/Low odds.
    Pass `custom_query` (or set HKJC_GQL_QUERY in Streamlit secrets) only if HKJC rotates the template.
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
        # Step 1: Collect match IDs that list CHL in definedPools or sellingPools
        root_a, err_a = _post_gql("allMatchList", HKJC_ALL_MATCH_LIST_QUERY, {})
        if err_a:
            return [], err_a

        all_listed = root_a.get("matches") or []
        chl_ids = []
        for m in all_listed:
            if preevent_only and str(m.get("status", "")).upper() != "PREEVENT":
                continue
            pi = m.get("poolInfo") or {}
            pools = set((pi.get("definedPools") or []) + (pi.get("sellingPools") or []))
            if "CHL" in pools and m.get("id"):
                chl_ids.append(str(m["id"]))

        if not chl_ids:
            return [], f"HKJC connected ({len(all_listed)} matches), but 0 upcoming matches currently list CHL pools."

        # Step 2: Fetch full CHL foPools in batches of `batch_size`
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
    Returns ({"lines": {line: {"over": float, "under": float, "source": str}}, "source": str} | None, meta).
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
    all_lines = {}  # line -> {"over": [...], "under": [...]}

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
    min_line: float = 6.5,
    max_line: float = 14.5,
) -> dict | None:
    """
    Evaluate all available corner O/U lines and return the single best +EV play
    (capped to reasonable liquid lines [min_line, max_line] to avoid extreme tails).
    """
    best = None
    for line_val, info in sorted(lines_dict.items()):
        ln = float(line_val)
        if ln < min_line or ln > max_line:
            continue
        p_o, p_u, p_push = PolyUNegBinCornerModel.prob_ou(mu_total, kappa, ln)
        for side, prob, odds in (
            ("Over", p_o, float(info["over"])),
            ("Under", p_u, float(info["under"])),
        ):
            if odds <= 1.01:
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
                "_sort_key": (ev_pct, -abs(ln - mu_total)),
            }
            if best is None or cand["_sort_key"] > best["_sort_key"]:
                best = cand

    if best is not None:
        best.pop("_sort_key", None)
    return best
