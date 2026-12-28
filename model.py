import io
import difflib
import requests
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom
import streamlit as st

LEAGUE_CONFIG = {
    "EPL": {"fd_code": "E0", "odds_key": "soccer_epl"},
    "La Liga": {"fd_code": "SP1", "odds_key": "soccer_spain_la_liga"},
    "Bundesliga": {"fd_code": "D1", "odds_key": "soccer_germany_bundesliga"},
    "Serie A": {"fd_code": "I1", "odds_key": "soccer_italy_serie_a"},
    "Ligue 1": {"fd_code": "F1", "odds_key": "soccer_france_ligue_one"},
}

TEAM_ALIASES = {
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Tottenham Hotspur": "Tottenham",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
    "Brighton and Hove Albion": "Brighton",
    "Brighton & Hove Albion": "Brighton",
    "Nottingham Forest": "Nott'm Forest",
    "AFC Bournemouth": "Bournemouth",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Hull City": "Hull",
    "Coventry City": "Coventry",
    "Sunderland": "Sunderland",
    "Southampton": "Southampton",
    "Burnley": "Burnley",
    "Sheffield United": "Sheffield United",
    "Atletico Madrid": "Ath Madrid",
    "Athletic Bilbao": "Ath Bilbao",
    "Real Betis": "Betis",
    "Real Sociedad": "Sociedad",
    "Deportivo Alaves": "Alaves",
    "Celta Vigo": "Celta",
    "Rayo Vallecano": "Vallecano",
    "RCD Espanyol": "Espanol",
    "RCD Mallorca": "Mallorca",
    "Real Valladolid": "Valladolid",
    "Bayern Munich": "Bayern Munich",
    "Borussia Dortmund": "Dortmund",
    "Bayer Leverkusen": "Leverkusen",
    "RB Leipzig": "RB Leipzig",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "Borussia Monchengladbach": "M'gladbach",
    "VfB Stuttgart": "Stuttgart",
    "VfL Wolfsburg": "Wolfsburg",
    "SC Freiburg": "Freiburg",
    "1. FSV Mainz 05": "Mainz",
    "FC Augsburg": "Augsburg",
    "TSG Hoffenheim": "Hoffenheim",
    "SV Werder Bremen": "Werder Bremen",
    "FC St. Pauli": "St Pauli",
    "1. FC Heidenheim": "Heidenheim",
    "1. FC Union Berlin": "Union Berlin",
    "VfL Bochum": "Bochum",
    "Inter Milan": "Inter",
    "AC Milan": "Milan",
    "AS Roma": "Roma",
    "Hellas Verona": "Verona",
    "Paris Saint Germain": "Paris SG",
    "Olympique de Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "AS Monaco": "Monaco",
    "Stade Rennais": "Rennes",
    "Stade Brestois 29": "Brest",
    "Stade de Reims": "Reims",
    "RC Lens": "Lens",
    "LOSC Lille": "Lille",
    "OGC Nice": "Nice",
    "RC Strasbourg": "Strasbourg",
    "AJ Auxerre": "Auxerre",
    "AS Saint-Etienne": "St Etienne",
    "Le Havre AC": "Le Havre",
    "Angers SCO": "Angers",
}


def _clean_team_str(name: str) -> str:
    s = str(name).strip()
    for suffix in (" A.F.C.", " F.C.", " AFC", " FC", " CF", " SC", " SV"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return s


def match_team_name(api_name: str, valid_teams: list[str]) -> str | None:
    if not api_name or not valid_teams:
        return None
    if api_name in valid_teams:
        return api_name
    cleaned = _clean_team_str(api_name)
    if cleaned in valid_teams:
        return cleaned
    if api_name in TEAM_ALIASES and TEAM_ALIASES[api_name] in valid_teams:
        return TEAM_ALIASES[api_name]
    if cleaned in TEAM_ALIASES and TEAM_ALIASES[cleaned] in valid_teams:
        return TEAM_ALIASES[cleaned]
    lower_map = {t.lower(): t for t in valid_teams}
    for cand in (api_name.lower(), cleaned.lower()):
        if cand in lower_map:
            return lower_map[cand]
    matches = difflib.get_close_matches(cleaned, valid_teams, n=1, cutoff=0.55)
    return matches[0] if matches else None


def _parse_fd_csv(csv_text: str, season: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text), on_bad_lines="skip")
    needed = ["Date", "HomeTeam", "AwayTeam", "HC", "AC"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
    df["Season"] = season

    num_cols = [
        "HC", "AC", "FTHG", "FTAG", "HTHG", "HTAG",
        "HS", "AS", "HST", "AST", "HF", "AF", "HR", "AR",
        "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
        "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "HC", "AC"]).copy()
    return df


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_league_data(league_name: str, seasons=("2627", "2526", "2425", "2324")) -> pd.DataFrame:
    """Fetch recent seasons from football-data.co.uk including goals, shots, and cards."""
    fd_code = LEAGUE_CONFIG[league_name]["fd_code"]
    dfs = []
    for season in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{fd_code}.csv"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200 or "HomeTeam" not in resp.text[:400]:
                continue
            df = _parse_fd_csv(resp.text, season)
            if df.empty:
                continue

            h_col = "AvgH" if df["AvgH"].notna().sum() > 20 else "B365H"
            d_col = "AvgD" if df["AvgD"].notna().sum() > 20 else "B365D"
            a_col = "AvgA" if df["AvgA"].notna().sum() > 20 else "B365A"
            o25_col = "Avg>2.5" if df["Avg>2.5"].notna().sum() > 20 else "B365>2.5"
            u25_col = "Avg<2.5" if df["Avg<2.5"].notna().sum() > 20 else "B365<2.5"

            df["OddsH"] = df[h_col]
            df["OddsD"] = df[d_col]
            df["OddsA"] = df[a_col]
            df["OddsO25"] = df[o25_col]
            df["OddsU25"] = df[u25_col]

            keep = [
                "Date", "Season", "HomeTeam", "AwayTeam",
                "HC", "AC", "FTHG", "FTAG", "HTHG", "HTAG",
                "HS", "AS", "HST", "AST", "HR", "AR",
                "OddsH", "OddsD", "OddsA", "OddsO25", "OddsU25",
            ]
            dfs.append(df[keep])
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame()

    full = pd.concat(dfs, ignore_index=True)
    full = full.dropna(subset=["OddsH", "OddsD", "OddsA", "OddsO25", "OddsU25"])
    full = full.sort_values("Date").reset_index(drop=True)

    # Market-implied fair probabilities
    inv_h, inv_d, inv_a = 1.0 / full["OddsH"], 1.0 / full["OddsD"], 1.0 / full["OddsA"]
    overround_1x2 = inv_h + inv_d + inv_a
    full["p_home"] = inv_h / overround_1x2
    full["p_away"] = inv_a / overround_1x2

    inv_o, inv_u = 1.0 / full["OddsO25"], 1.0 / full["OddsU25"]
    full["p_over25"] = inv_o / (inv_o + inv_u)

    full["SUP"] = 2.6 * (full["p_home"] - full["p_away"])
    full["TG"] = 2.65 + 2.1 * (full["p_over25"] - 0.50)
    full["TotalCorners"] = full["HC"] + full["AC"]
    return full


def fetch_latest_results_fresh(league_name: str, seasons=("2627", "2526")) -> pd.DataFrame:
    """Uncached fresh fetch specifically for the Check & Auto-Settle button."""
    fd_code = LEAGUE_CONFIG[league_name]["fd_code"]
    dfs = []
    for season in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{fd_code}.csv"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200 or "HomeTeam" not in resp.text[:400]:
                continue
            df = _parse_fd_csv(resp.text, season)
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).sort_values("Date").reset_index(drop=True)


def _compute_team_profiles(df: pd.DataFrame, window: int = 10) -> dict:
    """Compute recent rolling corner & corner-driver profiles (shots, HT 0-0, no-goal)."""
    teams = sorted(set(df["HomeTeam"]).union(set(df["AwayTeam"])))
    profiles = {}
    for team in teams:
        tm = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].tail(window)
        if tm.empty:
            continue
        is_home = tm["HomeTeam"] == team
        c_for = np.where(is_home, tm["HC"], tm["AC"])
        c_ag = np.where(is_home, tm["AC"], tm["HC"])
        s_for = np.where(is_home, tm["HS"], tm["AS"])
        sot_for = np.where(is_home, tm["HST"], tm["AST"])
        off_blocked = s_for - sot_for
        ht_0_0 = (tm["HTHG"] == 0) & (tm["HTAG"] == 0)
        team_no_goal = np.where(is_home, tm["FTHG"] == 0, tm["FTAG"] == 0)

        profiles[team] = {
            "games": len(tm),
            "avg_corners_for": float(np.nanmean(c_for)),
            "avg_corners_ag": float(np.nanmean(c_ag)),
            "avg_shots_for": float(np.nanmean(s_for)) if not np.all(np.isnan(s_for)) else np.nan,
            "avg_sot_for": float(np.nanmean(sot_for)) if not np.all(np.isnan(sot_for)) else np.nan,
            "avg_blocked_off_shots": float(np.nanmean(off_blocked)) if not np.all(np.isnan(off_blocked)) else np.nan,
            "ht_0_0_rate": float(np.nanmean(ht_0_0)) if tm["HTHG"].notna().any() else np.nan,
            "no_goal_rate": float(np.nanmean(team_no_goal)) if tm["FTHG"].notna().any() else np.nan,
        }
    return profiles


def fit_league_model(df: pd.DataFrame, half_life_days: float = 240.0) -> dict:
    """Fit time-decayed team-level Home & Away Negative Binomial corner GLMs."""
    df = df.copy()
    max_date = df["Date"].max()
    days_ago = (max_date - df["Date"]).dt.days.clip(lower=0)
    weights = np.exp(-np.log(2) * days_ago / half_life_days)

    teams = sorted(set(df["HomeTeam"]).union(set(df["AwayTeam"])))
    base_team = teams[0]
    non_base = teams[1:]

    def build_design_matrix(frame: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=frame.index)
        X["const"] = 1.0
        X["SUP"] = frame["SUP"].values
        X["SUP2"] = (frame["SUP"].values) ** 2
        X["TG"] = frame["TG"].values
        for t in non_base:
            X[f"H_{t}"] = (frame["HomeTeam"] == t).astype(float)
            X[f"A_{t}"] = (frame["AwayTeam"] == t).astype(float)
        return X

    X = build_design_matrix(df)
    y_home = df["HC"].values
    y_away = df["AC"].values

    def estimate_alpha(y, mu):
        excess_var = np.mean((y - mu) ** 2 - mu)
        denom = np.mean(mu ** 2)
        return float(np.clip(excess_var / max(denom, 1e-6), 0.01, 0.50))

    pois_h = sm.GLM(y_home, X, family=sm.families.Poisson(), freq_weights=weights).fit(maxiter=100)
    pois_a = sm.GLM(y_away, X, family=sm.families.Poisson(), freq_weights=weights).fit(maxiter=100)
    alpha_h = estimate_alpha(y_home, pois_h.mu)
    alpha_a = estimate_alpha(y_away, pois_a.mu)

    nb_h = sm.GLM(
        y_home, X, family=sm.families.NegativeBinomial(alpha=alpha_h), freq_weights=weights
    ).fit(maxiter=100)
    nb_a = sm.GLM(
        y_away, X, family=sm.families.NegativeBinomial(alpha=alpha_a), freq_weights=weights
    ).fit(maxiter=100)

    mu_tot = nb_h.mu + nb_a.mu
    y_tot = df["TotalCorners"].values
    alpha_tot = estimate_alpha(y_tot, mu_tot)
    kappa_tot = 1.0 / alpha_tot

    return {
        "nb_home": nb_h,
        "nb_away": nb_a,
        "alpha_home": alpha_h,
        "alpha_away": alpha_a,
        "alpha_tot": alpha_tot,
        "kappa_tot": kappa_tot,
        "teams": teams,
        "non_base": non_base,
        "base_team": base_team,
        "columns": list(X.columns),
        "n_matches": len(df),
        "latest_date": max_date.strftime("%Y-%m-%d"),
        "league_avg_corners": float(df["TotalCorners"].mean()),
        "team_profiles": _compute_team_profiles(df, window=10),
    }


def predict_match_corners(
    model_bundle: dict,
    home_team: str,
    away_team: str,
    odds_h: float,
    odds_d: float,
    odds_a: float,
    odds_o25: float,
    odds_u25: float,
) -> dict:
    inv_h, inv_d, inv_a = 1.0 / odds_h, 1.0 / odds_d, 1.0 / odds_a
    ov_1x2 = inv_h + inv_d + inv_a
    p_home = inv_h / ov_1x2
    p_away = inv_a / ov_1x2

    inv_o, inv_u = 1.0 / odds_o25, 1.0 / odds_u25
    p_o25 = inv_o / (inv_o + inv_u)

    sup = 2.6 * (p_home - p_away)
    tg = 2.65 + 2.1 * (p_o25 - 0.50)

    row = {col: 0.0 for col in model_bundle["columns"]}
    row["const"] = 1.0
    row["SUP"] = sup
    row["SUP2"] = sup ** 2
    row["TG"] = tg
    if f"H_{home_team}" in row:
        row[f"H_{home_team}"] = 1.0
    if f"A_{away_team}" in row:
        row[f"A_{away_team}"] = 1.0

    X_pred = pd.DataFrame([row])[model_bundle["columns"]]
    mu_h = float(model_bundle["nb_home"].predict(X_pred).iloc[0])
    mu_a = float(model_bundle["nb_away"].predict(X_pred).iloc[0])
    mu_tot = mu_h + mu_a

    kappa = model_bundle["kappa_tot"]
    p_nb = kappa / (kappa + mu_tot)

    lines = [8.5, 9.5, 10.5, 11.5]
    line_probs = {}
    for line in lines:
        k_under = int(np.floor(line))
        p_under = float(nbinom.cdf(k_under, kappa, p_nb))
        p_over = 1.0 - p_under
        line_probs[line] = {
            "p_over": p_over,
            "p_under": p_under,
            "fair_over": 1.0 / max(p_over, 1e-6),
            "fair_under": 1.0 / max(p_under, 1e-6),
        }

    return {
        "mu_home": mu_h,
        "mu_away": mu_a,
        "mu_total": mu_tot,
        "kappa": kappa,
        "p_nb": p_nb,
        "SUP": sup,
        "TG": tg,
        "line_probs": line_probs,
    }


def prob_for_custom_line(pred: dict, line: float) -> tuple[float, float, float]:
    """Return (p_over, p_under, p_push) for any half or whole corner line."""
    kappa, p_nb = pred["kappa"], pred["p_nb"]
    if abs(line - round(line)) < 1e-6:
        k = int(round(line))
        p_under = float(nbinom.cdf(k - 1, kappa, p_nb))
        p_push = float(nbinom.pmf(k, kappa, p_nb))
        p_over = max(0.0, 1.0 - p_under - p_push)
        return p_over, p_under, p_push
    k_under = int(np.floor(line))
    p_under = float(nbinom.cdf(k_under, kappa, p_nb))
    return 1.0 - p_under, p_under, 0.0


def calculate_ev(model_prob: float, decimal_odds: float, push_prob: float = 0.0) -> float:
    """Expected value % including push refund on whole lines."""
    loss_prob = max(0.0, 1.0 - model_prob - push_prob)
    ev = model_prob * (decimal_odds - 1.0) - loss_prob
    return ev * 100.0


def calculate_staking(
    model_prob: float,
    decimal_odds: float,
    ev_pct: float,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
) -> dict:
    """Calculate both Even (Flat) Stake and Confidence-Weighted Stake."""
    b = max(decimal_odds - 1.0, 1e-6)
    full_kelly = max(0.0, (model_prob * b - (1.0 - model_prob)) / b)
    q_kelly_pct = min(full_kelly * 0.25, 0.05)  # Quarter-Kelly capped at 5% bankroll

    if ev_pct >= 12.0:
        tier, mult = "Max (2.0u)", 2.0
    elif ev_pct >= 8.0:
        tier, mult = "High (1.5u)", 1.5
    elif ev_pct >= 5.0:
        tier, mult = "Medium (1.0u)", 1.0
    elif ev_pct >= 2.0:
        tier, mult = "Low (0.5u)", 0.5
    else:
        tier, mult = "Spec (0.25u)", 0.25

    flat_stake = round(float(flat_unit), 2)
    if sizing_mode == "Quarter-Kelly":
        conf_stake = round(max(flat_unit * 0.25, bankroll * q_kelly_pct), 2) if ev_pct > 0 else 0.0
    else:
        conf_stake = round(flat_unit * mult, 2)

    return {
        "confidence_tier": tier,
        "kelly_pct": round(q_kelly_pct * 100.0, 2),
        "flat_stake": flat_stake,
        "conf_stake": conf_stake,
    }


def grade_bet_outcome(bet_side: str, line: float, actual_total_corners: int, odds: float, flat_stake: float, conf_stake: float) -> dict:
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
        flat_pnl = round(flat_stake * (odds - 1.0), 2)
        conf_pnl = round(conf_stake * (odds - 1.0), 2)
    elif status == "Loss":
        flat_pnl = round(-flat_stake, 2)
        conf_pnl = round(-conf_stake, 2)
    else:
        flat_pnl = 0.0
        conf_pnl = 0.0

    return {"status": status, "flat_pnl": flat_pnl, "conf_pnl": conf_pnl}


def find_match_result_for_bet(bet_row: pd.Series, results_df: pd.DataFrame) -> dict | None:
    """Match a pending bet to a finished match in football-data.co.uk within +-2 days."""
    if results_df.empty:
        return None

    valid_teams = sorted(set(results_df["HomeTeam"]).union(set(results_df["AwayTeam"])))
    h_norm = match_team_name(str(bet_row["home_team"]), valid_teams)
    a_norm = match_team_name(str(bet_row["away_team"]), valid_teams)
    if not h_norm or not a_norm:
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
        flat_stake=float(bet_row["flat_stake"]),
        conf_stake=float(bet_row["conf_stake"]),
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


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_upcoming_fixtures_and_odds(league_name: str, api_key: str) -> tuple[list[dict], str | None]:
    """Fetch upcoming fixtures, 1X2 & Goals O/U 2.5 odds from The Odds API."""
    if not api_key:
        return [], "No ODDS_API_KEY configured."

    sport_key = LEAGUE_CONFIG[league_name]["odds_key"]
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": "eu,uk",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            return [], f"Odds API error {resp.status_code}: {resp.text[:160]}"
        events = resp.json()
    except Exception as e:
        return [], f"Odds API request failed: {e}"

    parsed = []
    for ev in events:
        home = ev.get("home_team")
        away = ev.get("away_team")
        commence = ev.get("commence_time")

        h_odds, d_odds, a_odds = [], [], []
        o25_odds, u25_odds = [], []

        for bm in ev.get("bookmakers", []):
            for mkt in bm.get("markets", []):
                if mkt["key"] == "h2h":
                    for o in mkt["outcomes"]:
                        if o["name"] == home:
                            h_odds.append(o["price"])
                        elif o["name"] == away:
                            a_odds.append(o["price"])
                        elif o["name"].lower() == "draw":
                            d_odds.append(o["price"])
                elif mkt["key"] == "totals":
                    for o in mkt["outcomes"]:
                        if abs(float(o.get("point", 0)) - 2.5) < 0.01:
                            if o["name"] == "Over":
                                o25_odds.append(o["price"])
                            elif o["name"] == "Under":
                                u25_odds.append(o["price"])

        if h_odds and d_odds and a_odds:
            parsed.append({
                "commence_time": commence,
                "home_api": home,
                "away_api": away,
                "odds_h": float(np.median(h_odds)),
                "odds_d": float(np.median(d_odds)),
                "odds_a": float(np.median(a_odds)),
                "odds_o25": float(np.median(o25_odds)) if o25_odds else 1.90,
                "odds_u25": float(np.median(u25_odds)) if u25_odds else 1.90,
            })

    return parsed, None
