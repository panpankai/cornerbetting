import difflib
import io
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom


try:
    HKT_TZ = ZoneInfo("Asia/Hong_Kong")
except Exception:
    HKT_TZ = timezone(timedelta(hours=8))


def now_hkt():
    return datetime.now(HKT_TZ)


LEAGUE_CODES = {
    "EPL": "E0",
    "LaLiga": "SP1",
    "SerieA": "I1",
    "Bundesliga": "D1",
    "Ligue1": "F1",
}

ODDS_API_SPORT_KEYS = {
    "EPL": "soccer_epl",
    "LaLiga": "soccer_spain_la_liga",
    "SerieA": "soccer_italy_serie_a",
    "Bundesliga": "soccer_germany_bundesliga",
    "Ligue1": "soccer_france_ligue_one",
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
    "luton town": "Luton",
    "sheffield united": "Sheffield United",
    "afc bournemouth": "Bournemouth",
    "crystal palace": "Crystal Palace",
    "aston villa": "Aston Villa",
    # LaLiga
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
    # SerieA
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
    # Ligue1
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


def _clean_name_key(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text).strip().lower()
    return text


def normalize_team_name(raw_name, known_teams=None):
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
        matches = difflib.get_close_matches(key, list(known_by_key.keys()), n=1, cutoff=0.72)
        if matches:
            return known_by_key[matches[0]], True

    return alias or str(raw_name).strip(), False


# ============================================================
# 1. Margin Removal & TG / SUP Extraction (Supports .0/.25/.5/.75)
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
    """Under and push probabilities for a half (.5) or whole (.0) goal line."""
    pmf = np.exp(_K_GRID * np.log(lam_total) - lam_total - _LOG_FACT)
    if abs(single_line - round(single_line)) < 1e-6:
        c = int(round(single_line))
        p_under = float(pmf[:c].sum()) if c > 0 else 0.0
        p_push = float(pmf[c]) if 0 <= c < len(pmf) else 0.0
        return p_under, p_push
    c_floor = int(np.floor(single_line))
    p_under = float(pmf[: c_floor + 1].sum()) if c_floor >= 0 else 0.0
    return p_under, 0.0


def extract_tg_sup(had_odds, ou_odds, goal_line=2.5):
    """Reverse-engineer implied Total Goals (TG) and Home Supremacy (SUP)."""
    p_H, p_D, _ = devig_shin(had_odds)
    _, p_L = devig_multiplicative(ou_odds)

    # Split quarter lines (e.g. 2.75 -> 2.5 & 3.0); whole/half lines keep c1 == c2
    c1 = np.floor(goal_line * 2.0) / 2.0
    c2 = np.ceil(goal_line * 2.0) / 2.0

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
        x0=[1.4, 1.1],
        method="L-BFGS-B",
        bounds=[(0.05, 8.0), (0.05, 8.0)],
        options={"maxiter": 60, "ftol": 1e-6},
    )
    l1_hat, l2_hat = res.x if np.all(np.isfinite(res.x)) else (1.4, 1.1)
    return float(l1_hat + l2_hat), float(l1_hat - l2_hat)


# ============================================================
# 2. League Target Encoding (Pre-Training Window Only)
# ============================================================

def mle_nb_kappa(y, kappa_cap=150.0):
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
# 3. Negative Binomial + Shape Regression (Upgraded Features)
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
    def prob_ou(lam, kap, corner_line):
        p_scipy = kap / (lam + kap)
        if float(corner_line).is_integer():
            c = int(corner_line)
            p_under = float(nbinom.cdf(c - 1, kap, p_scipy))
            p_push = float(nbinom.pmf(c, kap, p_scipy))
            p_over = float(1.0 - nbinom.cdf(c, kap, p_scipy))
        else:
            c_floor = int(np.floor(corner_line))
            p_under = float(nbinom.cdf(c_floor, kap, p_scipy))
            p_push = 0.0
            p_over = float(1.0 - p_under)
        return p_over, p_push, p_under

    @classmethod
    def fair_odds_for_line(cls, lam, kap, corner_line):
        p_over, p_push, p_under = cls.prob_ou(lam, kap, corner_line)
        fair_over = (1.0 - p_push) / p_over if p_over > 1e-9 else np.nan
        fair_under = (1.0 - p_push) / p_under if p_under > 1e-9 else np.nan
        return p_over, p_push, p_under, fair_over, fair_under

    @classmethod
    def fair_odds_ladder(cls, lam, kap, lines=(8.5, 9.5, 10.5, 11.5)):
        rows = []
        for ln in lines:
            po, pp, pu, fo, fu = cls.fair_odds_for_line(lam, kap, ln)
            rows.append({
                "Line": ln,
                "P(Over) %": round(po * 100.0, 1),
                "Fair Over": round(fo, 2) if pd.notna(fo) else np.nan,
                "P(Under) %": round(pu * 100.0, 1),
                "Fair Under": round(fu, 2) if pd.notna(fu) else np.nan,
            })
        return pd.DataFrame(rows)

    def predict_fixture(self, encoder, league, tg, sup, home_for, home_ag, away_for, away_ag):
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
        return float(lam[0]), float(kap[0]), float(vmr[0])

    def evaluate_fixture(self, encoder, league, tg, sup, home_for, home_ag, away_for, away_ag,
                         corner_line, odds_over=None, odds_under=None, min_ev=0.03):
        lam, kap, vmr = self.predict_fixture(
            encoder, league, tg, sup, home_for, home_ag, away_for, away_ag
        )
        p_over, p_push, p_under, fair_over, fair_under = self.fair_odds_for_line(lam, kap, corner_line)

        has_over = odds_over is not None and pd.notna(odds_over) and float(odds_over) > 1.0
        has_under = odds_under is not None and pd.notna(odds_under) and float(odds_under) > 1.0

        ev_over = (p_over * float(odds_over) + p_push - 1.0) if has_over else np.nan
        ev_under = (p_under * float(odds_under) + p_push - 1.0) if has_under else np.nan

        if has_over and (not has_under or ev_over >= ev_under):
            best_side, best_odds, best_ev = "Over", float(odds_over), ev_over
            decision = f"BET OVER" if best_ev >= min_ev else "PASS"
        elif has_under:
            best_side, best_odds, best_ev = "Under", float(odds_under), ev_under
            decision = f"BET UNDER" if best_ev >= min_ev else "PASS"
        else:
            best_side, best_odds, best_ev = "—", np.nan, np.nan
            decision = "Awaiting HKJC"

        return {
            "expected_corners": round(lam, 2),
            "kappa": round(kap, 2),
            "vmr": round(vmr, 3),
            "p_over": p_over,
            "p_push": p_push,
            "p_under": p_under,
            "fair_over": fair_over,
            "fair_under": fair_under,
            "ev_over": ev_over,
            "ev_under": ev_under,
            "best_side": best_side,
            "best_odds": best_odds,
            "best_ev": best_ev,
            "decision": decision,
        }


# ============================================================
# 4. Historical Data Loading & Venue-Shrunk Rolling Features
# ============================================================

def _pick_first_col(df, candidates):
    present = [c for c in candidates if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index, dtype=float)
    block = df[present].apply(pd.to_numeric, errors="coerce")
    return block.bfill(axis=1).iloc[:, 0]


def fetch_football_data(seasons=DEFAULT_SEASONS):
    """Fetch Big Five league corner + odds CSVs from football-data.co.uk."""
    frames = []
    notes = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for league, code in LEAGUE_CODES.items():
        loaded = 0
        for season in seasons:
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            try:
                resp = requests.get(url, headers=headers, timeout=12)
                if resp.status_code != 200 or len(resp.content) < 200:
                    continue
                raw = pd.read_csv(io.BytesIO(resp.content), encoding="latin-1")
                if not {"Date", "HomeTeam", "AwayTeam", "HC", "AC"}.issubset(raw.columns):
                    continue

                out = pd.DataFrame({
                    "Date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
                    "league": league,
                    "HomeTeam": raw["HomeTeam"].astype(str).str.strip(),
                    "AwayTeam": raw["AwayTeam"].astype(str).str.strip(),
                    "HC": pd.to_numeric(raw["HC"], errors="coerce"),
                    "AC": pd.to_numeric(raw["AC"], errors="coerce"),
                    "odds_h": _pick_first_col(raw, ["PSH", "AvgH", "B365H"]),
                    "odds_d": _pick_first_col(raw, ["PSD", "AvgD", "B365D"]),
                    "odds_a": _pick_first_col(raw, ["PSA", "AvgA", "B365A"]),
                    "odds_o": _pick_first_col(raw, ["P>2.5", "Avg>2.5", "B365>2.5"]),
                    "odds_u": _pick_first_col(raw, ["P<2.5", "Avg<2.5", "B365<2.5"]),
                })
                out = out.dropna()
                odds_cols = ["odds_h", "odds_d", "odds_a", "odds_o", "odds_u"]
                out = out[(out[odds_cols] > 1.0).all(axis=1)]
                out["total_corners"] = out["HC"] + out["AC"]
                frames.append(out)
                loaded += len(out)
            except Exception as exc:
                notes.append(f"{league} {season}: {type(exc).__name__}")
        notes.append(f"{league}: {loaded} matches")

    if not frames:
        return pd.DataFrame(), notes

    combined = pd.concat(frames, ignore_index=True).sort_values("Date").reset_index(drop=True)
    return combined, notes


def add_rolling_team_features(df, window=10, venue_window=8, venue_shrink=3.0, min_prior=3):
    """
    Leak-free venue-shrunk rolling averages for corners WON and CONCEDED.
    Blends last-8 Home/Away form with last-10 overall form to reduce small-sample noise.
    """
    work = df.sort_values("Date").reset_index(drop=True).copy()
    work["match_idx"] = np.arange(len(work))

    home_app = work[["match_idx", "Date", "league", "HomeTeam", "HC", "AC"]].rename(
        columns={"HomeTeam": "team", "HC": "c_for", "AC": "c_ag"}
    )
    home_app["side"] = "H"

    away_app = work[["match_idx", "Date", "league", "AwayTeam", "AC", "HC"]].rename(
        columns={"AwayTeam": "team", "AC": "c_for", "HC": "c_ag"}
    )
    away_app["side"] = "A"

    long_df = pd.concat([home_app, away_app], ignore_index=True)
    long_df = long_df.sort_values(["Date", "match_idx"]).reset_index(drop=True)

    # Overall rolling (strictly prior games)
    grp = long_df.groupby("team")
    long_df["ov_for"] = grp["c_for"].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["ov_ag"] = grp["c_ag"].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["prior_games"] = grp.cumcount()

    # Venue-specific rolling (strictly prior Home or Away games)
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

            lg_dict[tm] = {
                "home_for": round(hf, 2),
                "home_ag": round(ha, 2),
                "away_for": round(af, 2),
                "away_ag": round(aa, 2),
                "games": int(len(tgrp)),
            }
        team_stats[lg] = lg_dict

    filtered = work[(work["home_prior"] >= min_prior) & (work["away_prior"] >= min_prior)].copy()
    return filtered.reset_index(drop=True), team_stats, league_defaults


def get_team_venue_stats(team_stats, league_defaults, league, team, side="H"):
    """Return (corners_for, corners_conceded, matched_bool) for a team at Home ('H') or Away ('A')."""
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


# ============================================================
# 5. Live Upcoming Fixtures & Odds (The Odds API v4)
# ============================================================

def _extract_bookmaker_prices(bookmakers, home_team, away_team):
    """
    Extract 1X2 (h2h) and Totals odds.
    Prioritizes Pinnacle; falls back to EU bookmaker median when unavailable.
    """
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
    all_h2h = []
    all_tot = []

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

    final_h2h = pinn_h2h
    final_tot = pinn_tot
    src_parts = []

    if final_h2h is not None:
        src_parts.append("Pinn 1X2")
    elif all_h2h:
        arr = np.asarray(all_h2h, dtype=float)
        final_h2h = tuple(float(x) for x in np.median(arr, axis=0))
        src_parts.append("EU 1X2")

    if final_tot is not None:
        src_parts.append("Pinn O/U")
    elif all_tot:
        pts = [t[0] for t in all_tot]
        target_pt = min(set(pts), key=lambda p: (abs(p - 2.5), -pts.count(p)))
        matching = [t for t in all_tot if abs(t[0] - target_pt) < 1e-6]
        o_med = float(np.median([t[1] for t in matching]))
        u_med = float(np.median([t[2] for t in matching]))
        final_tot = (target_pt, o_med, u_med)
        src_parts.append("EU O/U")

    if final_h2h and final_tot:
        return final_h2h, final_tot, " / ".join(src_parts)
    return None, None, None


def fetch_upcoming_odds(api_key, leagues, team_stats, days_ahead=7):
    """
    Fetch upcoming fixtures and EU sharp odds (Pinnacle priority) from The Odds API v4.
    Costs 2 credits per queried league (h2h + totals in regions=eu).
    """
    rows = []
    meta = {"remaining": None, "used": None, "last_cost": None, "errors": []}
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(days=days_ahead)

    for league in leagues:
        sport_key = ODDS_API_SPORT_KEYS.get(league)
        if not sport_key:
            continue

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
            if "x-requests-remaining" in resp.headers:
                meta["remaining"] = resp.headers.get("x-requests-remaining")
            if "x-requests-used" in resp.headers:
                meta["used"] = resp.headers.get("x-requests-used")
            if "x-requests-last" in resp.headers:
                meta["last_cost"] = resp.headers.get("x-requests-last")

            if resp.status_code == 401:
                meta["errors"].append("401 Unauthorized — check your ODDS_API_KEY.")
                break
            if resp.status_code == 429:
                meta["errors"].append("429 Quota Exceeded — monthly Odds API credits exhausted.")
                break
            if resp.status_code != 200:
                meta["errors"].append(f"{league}: HTTP {resp.status_code}")
                continue

            events = resp.json()
            known_teams = list(team_stats.get(league, {}).keys())

            for ev in events:
                comm_str = ev.get("commence_time")
                if not comm_str:
                    continue
                comm_utc = pd.to_datetime(comm_str, utc=True).to_pydatetime()
                # Skip matches already in-play or outside horizon
                if comm_utc < now_utc or comm_utc > cutoff_utc:
                    continue

                raw_home = ev.get("home_team", "")
                raw_away = ev.get("away_team", "")
                h2h, tot, src = _extract_bookmaker_prices(ev.get("bookmakers", []), raw_home, raw_away)
                if not h2h or not tot:
                    continue

                home_norm, h_ok = normalize_team_name(raw_home, known_teams)
                away_norm, a_ok = normalize_team_name(raw_away, known_teams)
                comm_hkt = comm_utc.astimezone(HKT_TZ)

                rows.append({
                    "event_id": ev.get("id", f"{league}_{home_norm}_{away_norm}"),
                    "kickoff_hkt": comm_hkt.strftime("%Y-%m-%d %H:%M"),
                    "league": league,
                    "home": home_norm,
                    "away": away_norm,
                    "stats_matched": h_ok and a_ok,
                    "odds_source": src,
                    "had_h": round(h2h[0], 3),
                    "had_d": round(h2h[1], 3),
                    "had_a": round(h2h[2], 3),
                    "goal_line": float(tot[0]),
                    "ou_over": round(tot[1], 3),
                    "ou_under": round(tot[2], 3),
                    "hkjc_line": 9.5,
                    "hkjc_over": np.nan,
                    "hkjc_under": np.nan,
                })
        except Exception as exc:
            meta["errors"].append(f"{league}: {type(exc).__name__} ({exc})")

    df_out = pd.DataFrame(rows)
    if len(df_out) > 0:
        df_out = df_out.sort_values("kickoff_hkt").reset_index(drop=True)
    return df_out, meta


# ============================================================
# 6. Demo Data & Full Training Pipeline
# ============================================================

def generate_demo_data(n_matches=2800, seed=42):
    rng = np.random.default_rng(seed)
    teams_by_league = {
        "EPL": (10.2, 62.0, ["Arsenal", "Man City", "Liverpool", "Man United", "Chelsea", "Tottenham", "Aston Villa", "Newcastle", "Brighton", "Nott'm Forest", "Crystal Palace", "Fulham"]),
        "LaLiga": (9.4, 92.0, ["Real Madrid", "Barcelona", "Ath Madrid", "Sevilla", "Villarreal", "Ath Bilbao", "Sociedad", "Betis"]),
        "SerieA": (10.3, 44.0, ["Inter", "Milan", "Juventus", "Napoli", "Atalanta", "Roma", "Lazio", "Fiorentina"]),
        "Bundesliga": (9.7, 54.0, ["Bayern Munich", "Dortmund", "Leverkusen", "RB Leipzig", "Stuttgart", "Ein Frankfurt"]),
        "Ligue1": (9.5, 58.0, ["Paris SG", "Marseille", "Monaco", "Lyon", "Lille", "Nice"]),
    }

    start = pd.Timestamp("2023-08-12")
    dates = pd.to_datetime([start + pd.Timedelta(days=int(d)) for d in np.sort(rng.integers(0, 1220, n_matches))])
    lg_choices = list(teams_by_league.keys())

    rows = []
    att_str, def_weak = {}, {}
    for dt in dates:
        lg = rng.choice(lg_choices, p=[0.30, 0.20, 0.20, 0.15, 0.15])
        base_mu, true_kap, clubs = teams_by_league[lg]
        home, away = rng.choice(clubs, size=2, replace=False)

        for t in (home, away):
            att_str.setdefault(t, rng.uniform(4.1, 6.2))
            def_weak.setdefault(t, rng.uniform(3.9, 6.0))

        tg = float(rng.uniform(1.85, 3.75))
        sup = float(rng.normal(0.35, 0.78))
        h_rate = 0.55 * att_str[home] * 1.08 + 0.45 * def_weak[away] * 1.05
        a_rate = 0.55 * att_str[away] * 0.92 + 0.45 * def_weak[home] * 0.95
        mu_total = base_mu * (tg / 2.75) ** 0.32 * ((abs(sup) + 0.01) / 0.65) ** 0.03 * ((h_rate + a_rate) / 10.0) ** 0.35

        p_nb = true_kap / (mu_total + true_kap)
        total_c = int(rng.negative_binomial(true_kap, p_nb))
        share = np.clip(h_rate / (h_rate + a_rate), 0.25, 0.75)
        hc = int(rng.binomial(total_c, share))
        ac = total_c - hc

        rows.append({
            "Date": dt,
            "league": lg,
            "HomeTeam": home,
            "AwayTeam": away,
            "HC": hc,
            "AC": ac,
            "total_corners": total_c,
            "TG": round(tg, 3),
            "SUP": round(sup, 3),
        })

    return pd.DataFrame(rows)


def train_pipeline(raw_df, source_label="Synthetic Demo Data", progress_cb=None):
    df = raw_df.sort_values("Date").reset_index(drop=True).copy()

    if "TG" not in df.columns or "SUP" not in df.columns:
        tgs, sups = [], []
        total = len(df)
        for i, row in enumerate(df.itertuples(index=False)):
            tg, sup = extract_tg_sup(
                [row.odds_h, row.odds_d, row.odds_a],
                [row.odds_o, row.odds_u],
                goal_line=2.5,
            )
            tgs.append(tg)
            sups.append(sup)
            if progress_cb and (i % 250 == 0 or i == total - 1):
                progress_cb(min((i + 1) / total, 1.0))
        df["TG"] = tgs
        df["SUP"] = sups

    feat_df, team_stats, league_defaults = add_rolling_team_features(df, window=10, venue_window=8, min_prior=3)
    if len(feat_df) < 120:
        raise ValueError(f"Only {len(feat_df)} usable matches after rolling filter (need at least 120).")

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

    lam_te, kap_te, _ = model.predict_params(test_enc)
    y_te = test_enc["total_corners"].to_numpy(dtype=float)
    base_mu_te = np.exp(test_enc["enc_league_mean"].to_numpy(dtype=float))

    mae_model = float(np.mean(np.abs(y_te - lam_te)))
    mae_base = float(np.mean(np.abs(y_te - base_mu_te)))

    y_over95 = (y_te > 9.5).astype(float)
    p_over95 = np.clip(np.array([model.prob_ou(l, k, 9.5)[0] for l, k in zip(lam_te, kap_te)]), 1e-6, 1 - 1e-6)
    brier_95 = float(np.mean((y_over95 - p_over95) ** 2))
    logloss_95 = float(-np.mean(y_over95 * np.log(p_over95) + (1.0 - y_over95) * np.log(1.0 - p_over95)))

    lg_rows = []
    for lg, grp in feat_df.groupby("league"):
        yc = grp["total_corners"].to_numpy(dtype=float)
        mu_k = float(yc.mean())
        vmr_k = float(yc.var(ddof=1) / mu_k) if mu_k > 0 else np.nan
        lg_rows.append({
            "League": lg,
            "Matches": len(yc),
            "Avg Corners": round(mu_k, 2),
            "Var/Mean (VMR)": round(vmr_k, 3),
            "Enc. Kappa": round(float(np.exp(encoder.shape_map_.get(lg, encoder.global_log_kappa_))), 1),
        })
    league_summary = pd.DataFrame(lg_rows).sort_values("Avg Corners", ascending=False).reset_index(drop=True)

    return {
        "model": model,
        "encoder": encoder,
        "team_stats": team_stats,
        "league_defaults": league_defaults,
        "league_summary": league_summary,
        "metrics": {
            "total_matches": n,
            "pretrain_n": len(pretrain_df),
            "train_n": len(train_df),
            "test_n": len(test_df),
            "mae_model": mae_model,
            "mae_baseline": mae_base,
            "brier_95": brier_95,
            "logloss_95": logloss_95,
            "date_min": feat_df["Date"].min().strftime("%Y-%m-%d"),
            "date_max": feat_df["Date"].max().strftime("%Y-%m-%d"),
        },
        "source_label": source_label,
        "updated_at": now_hkt().strftime("%Y-%m-%d %H:%M HKT"),
        "fetch_notes": [],
    }
