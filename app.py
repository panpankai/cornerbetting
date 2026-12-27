from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

from model import (
    LEAGUE_CODES,
    extract_tg_sup,
    fetch_football_data,
    generate_demo_data,
    train_pipeline,
)


st.set_page_config(
    page_title="PolyU Corner Betting Tracker",
    page_icon="⚽",
    layout="wide",
)


# ============================================================
# Helpers & Session Initialization
# ============================================================

BET_COLUMNS = [
    "bet_id", "date", "league", "match", "line", "side",
    "odds", "stake", "status", "pinn_fair_close", "pnl", "clv_pct", "notes",
]

DEFAULT_SLATE = [
    {"date": date.today().isoformat(), "league": "EPL", "home": "Man Utd", "away": "Nottm Forest",
     "had_h": 2.08, "had_d": 3.70, "had_a": 3.30, "ou_over": 1.62, "ou_under": 2.15,
     "corner_line": 9.5, "c_over": 1.72, "c_under": 2.02},
    {"date": date.today().isoformat(), "league": "EPL", "home": "Arsenal", "away": "Chelsea",
     "had_h": 1.85, "had_d": 3.60, "had_a": 3.90, "ou_over": 1.70, "ou_under": 2.05,
     "corner_line": 10.5, "c_over": 1.98, "c_under": 1.78},
    {"date": date.today().isoformat(), "league": "SerieA", "home": "Inter", "away": "AC Milan",
     "had_h": 1.95, "had_d": 3.45, "had_a": 3.75, "ou_over": 1.82, "ou_under": 1.92,
     "corner_line": 9.5, "c_over": 1.86, "c_under": 1.88},
    {"date": date.today().isoformat(), "league": "LaLiga", "home": "Barcelona", "away": "Atletico",
     "had_h": 1.78, "had_d": 3.65, "had_a": 4.20, "ou_over": 1.75, "ou_under": 1.98,
     "corner_line": 9.5, "c_over": 1.95, "c_under": 1.80},
]


def empty_bets_df():
    return pd.DataFrame(columns=BET_COLUMNS)


def recalc_bets_df(df):
    if df is None or len(df) == 0:
        return empty_bets_df()
    out = df.copy()
    for col in BET_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    out = out[BET_COLUMNS].copy()
    out["bet_id"] = pd.to_numeric(out["bet_id"], errors="coerce")
    next_id = int(out["bet_id"].dropna().max()) + 1 if out["bet_id"].notna().any() else 1
    for idx in out.index[out["bet_id"].isna()]:
        out.at[idx, "bet_id"] = next_id
        next_id += 1
    out["bet_id"] = out["bet_id"].astype(int)

    out["date"] = out["date"].fillna(date.today().isoformat()).astype(str)
    out["league"] = out["league"].fillna("EPL").astype(str)
    out["match"] = out["match"].fillna("").astype(str)
    out["side"] = out["side"].fillna("Over").astype(str)
    out["status"] = out["status"].fillna("Pending").astype(str)
    out["notes"] = out["notes"].fillna("").astype(str)

    for ncol in ["line", "odds", "stake", "pinn_fair_close"]:
        out[ncol] = pd.to_numeric(out[ncol], errors="coerce")

    pnls, clvs = [], []
    for row in out.itertuples(index=False):
        odds = row.odds if pd.notna(row.odds) else 0.0
        stake = row.stake if pd.notna(row.stake) else 0.0
        if row.status == "Win":
            pnls.append(round(stake * (odds - 1.0), 2))
        elif row.status == "Loss":
            pnls.append(round(-stake, 2))
        else:
            pnls.append(0.0)

        if pd.notna(row.pinn_fair_close) and row.pinn_fair_close > 1.0 and odds > 1.0:
            clvs.append(round((odds / row.pinn_fair_close) - 1.0, 4))
        else:
            clvs.append(np.nan)

    out["pnl"] = pnls
    out["clv_pct"] = clvs
    return out.reset_index(drop=True)


def append_bet(new_row):
    cur = st.session_state["bets_df"]
    new_id = int(cur["bet_id"].max()) + 1 if len(cur) > 0 else 1
    new_row["bet_id"] = new_id
    combined = pd.concat([cur, pd.DataFrame([new_row])], ignore_index=True)
    st.session_state["bets_df"] = recalc_bets_df(combined)


def lookup_team_avg(team_stats, league, team, fallback=4.90):
    lg_map = team_stats.get(league, {})
    if team in lg_map:
        return float(lg_map[team])
    if lg_map:
        return round(float(np.mean(list(lg_map.values()))), 2)
    return fallback


# Boot default state cleanly
if "model_bundle" not in st.session_state:
    demo_raw = generate_demo_data()
    st.session_state["model_bundle"] = train_pipeline(demo_raw, source_label="Synthetic Demo Data")

if "bets_df" not in st.session_state:
    st.session_state["bets_df"] = empty_bets_df()

if "slate_df" not in st.session_state:
    st.session_state["slate_df"] = pd.DataFrame(DEFAULT_SLATE)


# ============================================================
# Sidebar: Update Button & Global Filters
# ============================================================

with st.sidebar:
    st.title("Corner Model Control")

    if st.button("Update Data & Retrain Model", type="primary", use_container_width=True):
        prog = st.progress(0.0, text="Downloading football-data.co.uk CSVs...")
        try:
            raw_df, notes = fetch_football_data()
            if len(raw_df) == 0:
                st.warning("Could not fetch live CSVs (network blocked or unavailable). Keeping current model.")
            else:
                prog.progress(0.05, text=f"Extracting TG/SUP across {len(raw_df):,} matches...")
                bundle = train_pipeline(
                    raw_df,
                    source_label="football-data.co.uk (Live)",
                    progress_cb=lambda f: prog.progress(min(0.05 + 0.9 * f, 0.98)),
                )
                bundle["fetch_notes"] = notes
                st.session_state["model_bundle"] = bundle
                prog.progress(1.0, text="Done!")
                st.success(f"Updated: {bundle['metrics']['total_matches']:,} matches trained.")
        except Exception as exc:
            st.error(f"Update failed: {exc}")
        finally:
            prog.empty()

    bundle = st.session_state["model_bundle"]
    st.caption(f"**Source:** {bundle['source_label']}")
    st.caption(f"**Updated:** {bundle['updated_at']}  |  **Rows:** {bundle['metrics']['total_matches']:,}")
    if bundle.get("fetch_notes"):
        with st.expander("Last fetch log"):
            for line in bundle["fetch_notes"]:
                st.text(line)

    st.divider()
    st.subheader("Scanner Filters")
    all_leagues = list(LEAGUE_CODES.keys())
    sel_leagues = st.multiselect("Leagues", all_leagues, default=all_leagues)
    min_ev_pct = st.slider("Minimum EV (%)", min_value=-15.0, max_value=15.0, value=0.0, step=0.5)
    odds_range = st.slider("Odds Range", min_value=1.20, max_value=3.50, value=(1.60, 2.60), step=0.05)
    side_filter = st.radio("Side", ["All", "Over", "Under"], horizontal=True)
    default_stake = st.number_input("Default Stake ($)", min_value=1.0, value=100.0, step=10.0)


# ============================================================
# Main Layout
# ============================================================

st.title("PolyU Negative Binomial Corner Dashboard")
st.caption("Shin (HAD) + Multiplicative (O/U 2.5) implied TG/SUP extraction with league-varying dispersion.")

tab_scan, tab_hist, tab_perf = st.tabs([
    "Scanner & Calculator",
    "Betting History",
    "Performance & Model",
])

model = bundle["model"]
encoder = bundle["encoder"]
team_stats = bundle["team_stats"]


# ------------------------------------------------------------
# TAB 1: Scanner & Single-Match Calculator
# ------------------------------------------------------------
with tab_scan:
    st.subheader("Quick Match Calculator (HKJC / Manual Odds)")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        calc_league = st.selectbox("League", all_leagues, index=0, key="calc_league")
        teams_list = sorted(team_stats.get(calc_league, {}).keys()) or ["Home Team", "Away Team"]
        calc_home = st.selectbox("Home Team", teams_list, index=0, key=f"calc_h_{calc_league}")
        calc_away = st.selectbox(
            "Away Team", teams_list, index=1 if len(teams_list) > 1 else 0, key=f"calc_a_{calc_league}"
        )
    with c2:
        default_h_avg = lookup_team_avg(team_stats, calc_league, calc_home)
        default_a_avg = lookup_team_avg(team_stats, calc_league, calc_away)
        h_avg = st.number_input(
            "Home Avg Corners Won (last 10)", 1.0, 12.0, default_h_avg, 0.1,
            key=f"h_avg_{calc_league}_{calc_home}",
        )
        a_avg = st.number_input(
            "Away Avg Corners Won (last 10)", 1.0, 12.0, default_a_avg, 0.1,
            key=f"a_avg_{calc_league}_{calc_away}",
        )
        goal_line = st.number_input("Goal O/U Line", 1.5, 4.5, 2.5, 1.0, key="calc_gline")
    with c3:
        had_h = st.number_input("HAD Home Odds", 1.05, 30.0, 2.08, 0.01, key="calc_had_h")
        had_d = st.number_input("HAD Draw Odds", 1.50, 20.0, 3.70, 0.01, key="calc_had_d")
        had_a = st.number_input("HAD Away Odds", 1.05, 30.0, 3.30, 0.01, key="calc_had_a")
        ou_o = st.number_input("Goals Over Odds", 1.05, 10.0, 1.62, 0.01, key="calc_ou_o")
        ou_u = st.number_input("Goals Under Odds", 1.05, 10.0, 2.15, 0.01, key="calc_ou_u")
    with c4:
        c_line = st.number_input("Corner Line (e.g. 9.5 or 10.0)", 5.5, 16.5, 9.5, 0.5, key="calc_cline")
        c_over = st.number_input("Corner Over Odds", 1.05, 10.0, 1.72, 0.01, key="calc_co")
        c_under = st.number_input("Corner Under Odds", 1.05, 10.0, 2.02, 0.01, key="calc_cu")
        bet_stake = st.number_input("Bet Stake ($)", 1.0, 100000.0, float(default_stake), 10.0, key="calc_stake")
        bet_note = st.text_input("Optional Note", placeholder="e.g. Lineup confirmed", key="calc_note")

    tg_val, sup_val = extract_tg_sup([had_h, had_d, had_a], [ou_o, ou_u], goal_line=goal_line)
    ev_res = model.evaluate_fixture(
        encoder, calc_league, tg_val, sup_val, h_avg, a_avg, c_line, c_over, c_under, min_ev=min_ev_pct / 100.0
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Implied TG / SUP", f"{tg_val:.2f} / {sup_val:+.2f}")
    m2.metric("Expected Corners", f"{ev_res['expected_corners']:.2f}", f"VMR {ev_res['vmr']:.3f}")
    m3.metric(
        f"Over {c_line}",
        f"{ev_res['p_over'] * 100:.1f}%",
        f"EV {ev_res['ev_over'] * 100:+.2f}% (fair {ev_res['fair_over']:.2f})" if pd.notna(ev_res["fair_over"]) else "—",
    )
    m4.metric(
        f"Under {c_line}",
        f"{ev_res['p_under'] * 100:.1f}%",
        f"EV {ev_res['ev_under'] * 100:+.2f}% (fair {ev_res['fair_under']:.2f})" if pd.notna(ev_res["fair_under"]) else "—",
    )
    m5.metric("Signal", ev_res["decision"], f"Push {ev_res['p_push'] * 100:.1f}%" if ev_res["p_push"] > 0 else "Half-line")

    b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
    with b_col1:
        if st.button(f"Log Over {c_line} @ {c_over:.2f}", use_container_width=True):
            append_bet({
                "date": date.today().isoformat(), "league": calc_league,
                "match": f"{calc_home} vs {calc_away}", "line": c_line, "side": "Over",
                "odds": c_over, "stake": bet_stake, "status": "Pending",
                "pinn_fair_close": np.nan, "notes": bet_note,
            })
            st.success(f"Logged Over {c_line} for {calc_home} vs {calc_away}.")
    with b_col2:
        if st.button(f"Log Under {c_line} @ {c_under:.2f}", use_container_width=True):
            append_bet({
                "date": date.today().isoformat(), "league": calc_league,
                "match": f"{calc_home} vs {calc_away}", "line": c_line, "side": "Under",
                "odds": c_under, "stake": bet_stake, "status": "Pending",
                "pinn_fair_close": np.nan, "notes": bet_note,
            })
            st.success(f"Logged Under {c_line} for {calc_home} vs {calc_away}.")
    with b_col3:
        if st.button("Add Fixture to Slate Table", use_container_width=True):
            new_fix = pd.DataFrame([{
                "date": date.today().isoformat(), "league": calc_league, "home": calc_home, "away": calc_away,
                "had_h": had_h, "had_d": had_d, "had_a": had_a, "ou_over": ou_o, "ou_under": ou_u,
                "corner_line": c_line, "c_over": c_over, "c_under": c_under,
            }])
            st.session_state["slate_df"] = pd.concat([st.session_state["slate_df"], new_fix], ignore_index=True)
            st.success("Added fixture to scanner slate.")

    st.divider()
    st.subheader("Filtered Match Slate Scanner")

    with st.expander("Upload Fixture Slate CSV (optional)"):
        st.caption("Expected columns: `date, league, home, away, had_h, had_d, had_a, ou_over, ou_under, corner_line, c_over, c_under`")
        up_slate = st.file_uploader("Upload fixtures CSV", type=["csv"], key="slate_uploader")
        if up_slate is not None:
            try:
                sdf = pd.read_csv(up_slate)
                st.session_state["slate_df"] = sdf
                st.success(f"Loaded {len(sdf)} fixtures.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    slate_rows = []
    for fx in st.session_state["slate_df"].itertuples(index=False):
        try:
            tg_f, sup_f = extract_tg_sup([fx.had_h, fx.had_d, fx.had_a], [fx.ou_over, fx.ou_under], goal_line=2.5)
            h_f = lookup_team_avg(team_stats, fx.league, fx.home)
            a_f = lookup_team_avg(team_stats, fx.league, fx.away)
            r = model.evaluate_fixture(
                encoder, fx.league, tg_f, sup_f, h_f, a_f,
                fx.corner_line, fx.c_over, fx.c_under, min_ev=min_ev_pct / 100.0,
            )
            slate_rows.append({
                "Date": str(fx.date),
                "League": str(fx.league),
                "Match": f"{fx.home} vs {fx.away}",
                "TG": round(tg_f, 2),
                "SUP": round(sup_f, 2),
                "Exp. Corners": r["expected_corners"],
                "Line": float(fx.corner_line),
                "Best Side": r["best_side"],
                "Odds": r["best_odds"],
                "Model Prob %": round((r["p_over"] if r["best_side"] == "Over" else r["p_under"]) * 100.0, 1),
                "EV %": round(r["best_ev"] * 100.0, 2),
                "Decision": r["decision"],
            })
        except Exception:
            continue

    scan_df = pd.DataFrame(slate_rows)
    if len(scan_df) > 0:
        mask = (
            scan_df["League"].isin(sel_leagues)
            & (scan_df["EV %"] >= min_ev_pct)
            & (scan_df["Odds"].between(odds_range[0], odds_range[1]))
        )
        if side_filter != "All":
            mask &= scan_df["Best Side"] == side_filter
        filtered_scan = scan_df[mask].sort_values("EV %", ascending=False).reset_index(drop=True)
        st.dataframe(filtered_scan, use_container_width=True, hide_index=True)
        if len(filtered_scan) == 0:
            st.info("No fixtures match your current sidebar filters. Lower Minimum EV% or widen Odds Range.")
    else:
        st.info("Slate is empty. Add a match above or upload a fixture CSV.")


# ------------------------------------------------------------
# TAB 2: Betting History & Backup
# ------------------------------------------------------------
with tab_hist:
    st.subheader("Betting History Ledger")
    st.caption(
        "Community Cloud clears session memory when the app sleeps. "
        "Download your CSV backup after logging bets, and re-upload it anytime (or connect Supabase later)."
    )

    bets_df = st.session_state["bets_df"]
    settled = bets_df[bets_df["status"].isin(["Win", "Loss", "Push"])]
    wl = bets_df[bets_df["status"].isin(["Win", "Loss"])]
    wins = int((wl["status"] == "Win").sum())
    win_rate = (wins / len(wl) * 100.0) if len(wl) > 0 else 0.0
    net_pnl = float(settled["pnl"].sum()) if len(settled) > 0 else 0.0
    staked_settled = float(settled["stake"].sum()) if len(settled) > 0 else 0.0
    roi_pct = (net_pnl / staked_settled * 100.0) if staked_settled > 0 else 0.0
    clv_valid = bets_df["clv_pct"].dropna()
    avg_clv = float(clv_valid.mean() * 100.0) if len(clv_valid) > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Bets", len(bets_df), f"{len(settled)} settled")
    k2.metric("Win Rate", f"{win_rate:.1f}%", f"{wins}W-{len(wl) - wins}L")
    k3.metric("Net P/L", f"${net_pnl:+,.2f}")
    k4.metric("ROI %", f"{roi_pct:+.2f}%")
    k5.metric("Avg CLV %", f"{avg_clv:+.2f}%", f"{len(clv_valid)} logged")

    edited_bets = st.data_editor(
        bets_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        disabled=["bet_id", "pnl", "clv_pct"],
        column_config={
            "side": st.column_config.SelectboxColumn("side", options=["Over", "Under"], required=True),
            "status": st.column_config.SelectboxColumn("status", options=["Pending", "Win", "Loss", "Push"], required=True),
            "odds": st.column_config.NumberColumn("odds", format="%.2f", min_value=1.01),
            "stake": st.column_config.NumberColumn("stake", format="%.2f", min_value=0.0),
            "pinn_fair_close": st.column_config.NumberColumn("pinn_fair_close", format="%.3f", min_value=1.01),
            "pnl": st.column_config.NumberColumn("pnl", format="%.2f"),
            "clv_pct": st.column_config.NumberColumn("clv_pct", format="%.4f"),
        },
        key="bets_editor",
    )

    a1, a2, a3 = st.columns([1.2, 1.2, 2])
    with a1:
        if st.button("Save History Changes", type="primary", use_container_width=True):
            st.session_state["bets_df"] = recalc_bets_df(edited_bets)
            st.success("History recalculated and saved.")
            st.rerun()
    with a2:
        st.download_button(
            "Download Backup CSV",
            data=bets_df.to_csv(index=False).encode("utf-8"),
            file_name=f"corner_bet_history_{date.today().isoformat()}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with a3:
        up_hist = st.file_uploader("Restore History CSV", type=["csv"], label_visibility="collapsed", key="hist_uploader")
        if up_hist is not None and st.button("Load Uploaded CSV"):
            try:
                loaded_hist = pd.read_csv(up_hist)
                st.session_state["bets_df"] = recalc_bets_df(loaded_hist)
                st.success(f"Restored {len(loaded_hist)} bets.")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to restore CSV: {exc}")


# ------------------------------------------------------------
# TAB 3: Performance & Model Diagnostics
# ------------------------------------------------------------
with tab_perf:
    st.subheader("Betting Performance")
    settled_df = st.session_state["bets_df"]
    settled_df = settled_df[settled_df["status"].isin(["Win", "Loss", "Push"])].copy()

    if len(settled_df) > 0:
        settled_df["Cumulative P/L ($)"] = settled_df["pnl"].cumsum()
        st.line_chart(settled_df.set_index("bet_id")["Cumulative P/L ($)"])

        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Breakdown by League**")
            lg_grp = settled_df.groupby("league").agg(
                Bets=("bet_id", "count"),
                Staked=("stake", "sum"),
                Net_PnL=("pnl", "sum"),
            ).reset_index()
            lg_grp["ROI %"] = (lg_grp["Net_PnL"] / lg_grp["Staked"].replace(0, np.nan) * 100.0).round(2)
            st.dataframe(lg_grp, use_container_width=True, hide_index=True)
        with p2:
            st.markdown("**Breakdown by Side**")
            sd_grp = settled_df.groupby("side").agg(
                Bets=("bet_id", "count"),
                Staked=("stake", "sum"),
                Net_PnL=("pnl", "sum"),
            ).reset_index()
            sd_grp["ROI %"] = (sd_grp["Net_PnL"] / sd_grp["Staked"].replace(0, np.nan) * 100.0).round(2)
            st.dataframe(sd_grp, use_container_width=True, hide_index=True)
    else:
        st.info("No settled bets yet. Mark bets as Win, Loss, or Push in the Betting History tab to see charts.")

    st.divider()
    st.subheader("Model Validation (Chronological Holdout Split)")
    mt = bundle["metrics"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Holdout MAE (Model)", f"{mt['mae_model']:.3f}", f"vs {mt['mae_baseline']:.3f} league mean")
    d2.metric("Over 9.5 Brier Score", f"{mt['brier_95']:.4f}")
    d3.metric("Over 9.5 Log Loss", f"{mt['logloss_95']:.4f}")
    d4.metric("Date Range", f"{mt['test_n']} test", f"{mt['date_min']} to {mt['date_max']}")

    st.markdown("**League Corner Dispersion (Fitted on Pre-Training Window)**")
    st.dataframe(bundle["league_summary"], use_container_width=True, hide_index=True)

    c_b, c_a = st.columns(2)
    with c_b:
        coef_names = ["intercept"] + model.mean_features
        st.markdown("**Mean Equation Weights ($\\log \\lambda$)**")
        st.dataframe(
            pd.DataFrame({"Feature": coef_names, "Beta": np.round(model.beta_, 4)}),
            use_container_width=True, hide_index=True,
        )
    with c_a:
        shape_names = ["intercept"] + model.shape_features
        st.markdown("**Shape Equation Weights ($\\log \\kappa$)**")
        st.dataframe(
            pd.DataFrame({"Feature": shape_names, "Alpha": np.round(model.alpha_, 4)}),
            use_container_width=True, hide_index=True,
        )
