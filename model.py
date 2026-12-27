import io
from datetime import datetime
import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom


LEAGUE_CODES = {
    "EPL": "E0",
    "LaLiga": "SP1",
    "SerieA": "I1",
    "Bundesliga": "D1",
    "Ligue1": "F1",
}

DEFAULT_SEASONS = ("2324", "2425", "2526", "2627")

_K_GRID = np.arange(15, dtype=float)
_LOG_FACT = gammaln(_K_GRID + 1.0)


# ============================================================
# 1. Margin Removal & TG / SUP Extraction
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


def extract_tg_sup(had_odds, ou_odds, goal_line=2.5):
    """Reverse-engineer implied Total Goals (TG) and Home Supremacy (SUP)."""
    p_H, p_D, _ = devig_shin(had_odds)
    _, p_L = devig_multiplicative(ou_odds)

    under_cutoff = int(np.floor(goal_line))
    u_grid = np.arange(under_cutoff + 1, dtype=float)
    u_log_fact = _LOG_FACT[: under_cutoff + 1] if under_cutoff < len(_LOG_FACT) else gammaln(u_grid + 1.0)

    def loss(params):
        l1, l2 = params
        pmf1 = np.exp(_K_GRID * np.log(l1) - l1 - _LOG_FACT)
        pmf2 = np.exp(_K_GRID * np.log(l2) - l2 - _LOG_FACT)
        mat = np.outer(pmf1, pmf2)
        p_H_hat = np.tril(mat, k=-1).sum()
        p_D_hat = np.trace(mat)
        lt = l1 + l2
        p_L_hat = np.exp(u_grid * np.log(lt) - lt - u_log_fact).sum()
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
# 3. Negative Binomial + Shape Regression (PolyU Model C)
# ============================================================

class PolyUNegBinCornerModel:
    def __init__(self, l2_reg=1e-2):
        self.l2_reg = l2_reg
        self.mean_features = [
            "log_TG",
            "log_abs_SUP",
            "enc_league_mean",
            "log_home_corn_avg",
            "log_away_corn_avg",
        ]
        self.shape_features = ["enc_league_shape"]

    def _build_matrices(self, df):
        work = df.copy()
        work["log_TG"] = np.log(np.clip(work["TG"], 0.1, None))
        work["log_abs_SUP"] = np.log(np.abs(work["SUP"]) + 0.01)
        work["log_home_corn_avg"] = np.log(np.clip(work["home_corn_avg"], 0.0, None) + 0.01)
        work["log_away_corn_avg"] = np.log(np.clip(work["away_corn_avg"], 0.0, None) + 0.01)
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

    def evaluate_fixture(self, encoder, league, tg, sup, home_avg, away_avg,
                         corner_line, odds_over, odds_under, min_ev=0.03):
        row = encoder.transform(pd.DataFrame([{
            "league": league,
            "TG": float(tg),
            "SUP": float(sup),
            "home_corn_avg": float(home_avg),
            "away_corn_avg": float(away_avg),
        }]))
        lam, kap, vmr = self.predict_params(row)
        lam, kap, vmr = float(lam[0]), float(kap[0]), float(vmr[0])
        p_over, p_push, p_under = self.prob_ou(lam, kap, corner_line)

        ev_over = p_over * float(odds_over) + p_push - 1.0
        ev_under = p_under * float(odds_under) + p_push - 1.0
        fair_over = (1.0 - p_push) / p_over if p_over > 1e-9 else np.nan
        fair_under = (1.0 - p_push) / p_under if p_under > 1e-9 else np.nan

        if ev_over >= ev_under:
            best_side, best_odds, best_ev = "Over", float(odds_over), ev_over
        else:
            best_side, best_odds, best_ev = "Under", float(odds_under), ev_under

        decision = f"BET {best_side.upper()}" if best_ev >= min_ev else "PASS"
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
# 4. Data Loading, Rolling Features & Training Pipeline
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


def add_rolling_team_features(df, window=10, min_prior=3):
    """Add leak-free rolling team corner averages and return latest team lookup."""
    work = df.sort_values("Date").reset_index(drop=True).copy()
    work["match_idx"] = np.arange(len(work))

    home_app = work[["match_idx", "Date", "league", "HomeTeam", "HC"]].rename(
        columns={"HomeTeam": "team", "HC": "corners_for"}
    )
    home_app["side"] = "H"
    away_app = work[["match_idx", "Date", "league", "AwayTeam", "AC"]].rename(
        columns={"AwayTeam": "team", "AC": "corners_for"}
    )
    away_app["side"] = "A"

    long_df = pd.concat([home_app, away_app], ignore_index=True)
    long_df = long_df.sort_values(["Date", "match_idx"]).reset_index(drop=True)

    grp = long_df.groupby("team")["corners_for"]
    long_df["roll_avg"] = grp.transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df["prior_games"] = grp.cumcount()

    h_feat = long_df[long_df["side"] == "H"][["match_idx", "roll_avg", "prior_games"]].rename(
        columns={"roll_avg": "home_corn_avg", "prior_games": "home_prior"}
    )
    a_feat = long_df[long_df["side"] == "A"][["match_idx", "roll_avg", "prior_games"]].rename(
        columns={"roll_avg": "away_corn_avg", "prior_games": "away_prior"}
    )

    work = work.merge(h_feat, on="match_idx", how="left").merge(a_feat, on="match_idx", how="left")

    # Latest rolling average INCLUDING the most recent finished match (for upcoming predictions)
    latest_rows = (
        long_df.groupby(["league", "team"])["corners_for"]
        .apply(lambda s: float(s.tail(window).mean()))
        .reset_index()
        .rename(columns={"corners_for": "latest_avg"})
    )
    team_stats = {}
    for lg, lg_grp in latest_rows.groupby("league"):
        team_stats[lg] = dict(zip(lg_grp["team"], lg_grp["latest_avg"].round(2)))

    filtered = work[(work["home_prior"] >= min_prior) & (work["away_prior"] >= min_prior)].copy()
    return filtered.reset_index(drop=True), team_stats


def generate_demo_data(n_matches=2800, seed=42):
    """Instant synthetic Big Five dataset so the dashboard works on first load."""
    rng = np.random.default_rng(seed)
    teams_by_league = {
        "EPL": (10.2, 62.0, ["Arsenal", "Man City", "Liverpool", "Man Utd", "Chelsea", "Tottenham", "Aston Villa", "Newcastle", "Brighton", "Nottm Forest", "Brentford", "Fulham"]),
        "LaLiga": (9.4, 92.0, ["Real Madrid", "Barcelona", "Atletico", "Sevilla", "Villarreal", "Athletic Club", "Real Sociedad", "Betis"]),
        "SerieA": (10.3, 44.0, ["Inter", "AC Milan", "Juventus", "Napoli", "Atalanta", "Roma", "Lazio", "Fiorentina"]),
        "Bundesliga": (9.7, 54.0, ["Bayern Munich", "Dortmund", "Leverkusen", "RB Leipzig", "Stuttgart", "Frankfurt"]),
        "Ligue1": (9.5, 58.0, ["PSG", "Marseille", "Monaco", "Lyon", "Lille", "Nice"]),
    }

    start = pd.Timestamp("2023-08-12")
    dates = pd.to_datetime([start + pd.Timedelta(days=int(d)) for d in np.sort(rng.integers(0, 1220, n_matches))])
    lg_choices = list(teams_by_league.keys())

    rows = []
    team_strength = {}
    for dt in dates:
        lg = rng.choice(lg_choices, p=[0.30, 0.20, 0.20, 0.15, 0.15])
        base_mu, true_kap, clubs = teams_by_league[lg]
        home, away = rng.choice(clubs, size=2, replace=False)

        for t in (home, away):
            team_strength.setdefault(t, rng.uniform(4.0, 6.2))

        tg = float(rng.uniform(1.85, 3.75))
        sup = float(rng.normal(0.35, 0.78))
        h_rate = team_strength[home] * 1.07
        a_rate = team_strength[away] * 0.93
        mu_total = base_mu * (tg / 2.75) ** 0.34 * ((abs(sup) + 0.01) / 0.65) ** 0.03 * ((h_rate + a_rate) / 10.2) ** 0.35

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


def train_pipeline(raw_df, source_label="Demo Data", progress_cb=None):
    """Run full leak-free split, encode leagues, fit NB+Shape model, and evaluate."""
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

    feat_df, team_stats = add_rolling_team_features(df, window=10, min_prior=3)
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
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "fetch_notes": [],
    }
