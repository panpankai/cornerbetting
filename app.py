import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

from model import (
    LEAGUE_CONFIG,
    fetch_league_data,
    fetch_latest_results_fresh,
    fit_league_model,
    predict_match_corners,
    prob_for_custom_line,
    calculate_ev,
    calculate_staking,
    grade_bet_outcome,
    find_match_result_for_bet,
    fetch_upcoming_fixtures_and_odds,
    match_team_name,
)
from db import (
    is_cloud_connected,
    load_bets,
    bet_exists,
    insert_bets,
    update_bet,
    delete_bet,
)

st.set_page_config(page_title="Corner Edge — Pro Quantitative Corner Model", layout="wide")

HKT = timezone(timedelta(hours=8))

# --- Sidebar Controls ---
st.sidebar.title("Corner Edge Engine")
selected_league = st.sidebar.selectbox("Select League", list(LEAGUE_CONFIG.keys()))

st.sidebar.subheader("Staking & Confidence Settings")
flat_unit = st.sidebar.number_input("Even (Flat) Bet Size ($)", min_value=10.0, max_value=10000.0, value=100.0, step=10.0)
sizing_mode = st.sidebar.radio("Confidence Bet Sizing", ["EV Tiers", "Quarter-Kelly"], horizontal=True)
bankroll = st.sidebar.number_input("Bankroll ($ for Quarter-Kelly)", min_value=200.0, max_value=500000.0, value=2000.0, step=100.0)
min_ev_threshold = st.sidebar.slider("Min +EV Edge Threshold (%)", 0.0, 15.0, 3.0, 0.5)
half_life = st.sidebar.slider("Time-Decay Half-Life (Days)", 90, 450, 240, 30)

st.sidebar.markdown("---")
api_key = ""
try:
    api_key = st.secrets.get("ODDS_API_KEY", "")
except Exception:
    api_key = ""

if not api_key:
    api_key = st.sidebar.text_input("The Odds API Key", type="password")
else:
    st.sidebar.success("Odds API Key: Connected")

if is_cloud_connected():
    st.sidebar.success("Cloud DB: Supabase Connected")
else:
    st.sidebar.warning("Storage: Local Session (Add Supabase Secrets for Permanent Save)")

if st.sidebar.button("Refresh Model & Odds", width="stretch"):
    st.cache_data.clear()
    st.rerun()

# --- Load & Fit Model ---
with st.spinner(f"Training Negative Binomial corner model for {selected_league}..."):
    df_hist = fetch_league_data(selected_league)

if df_hist.empty:
    st.error(f"Could not download historical data for {selected_league}.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_trained_model(league_key: str, n_rows: int, latest_str: str, hl: float, _df: pd.DataFrame):
    return fit_league_model(_df, half_life_days=hl)


model_bundle = get_trained_model(
    selected_league, len(df_hist), str(df_hist["Date"].max()), half_life, df_hist
)

st.title(f"Corner Edge — {selected_league}")
st.caption(
    f"Trained on {model_bundle['n_matches']} matches through {model_bundle['latest_date']} | "
    f"League Avg: {model_bundle['league_avg_corners']:.2f} corners | "
    f"Dispersion κ = {model_bundle['kappa_tot']:.2f}"
)

tab_slate, tab_calc, tab_ledger = st.tabs([
    "Upcoming Slate (+EV Scanner)",
    "Quick Match Calculator",
    "Bet Ledger, Auto-Settle & Drivers",
])

# ==============================================================================
# TAB 1: UPCOMING SLATE & BATCH RECORDER
# ==============================================================================
with tab_slate:
    st.subheader(f"Upcoming {selected_league} Fixtures — Corner Projection & Staking")
    c_line, c_over, c_under = st.columns(3)
    with c_line:
        slate_line = st.selectbox("Reference Corner Line", [8.5, 9.5, 10.5, 11.5], index=1)
    with c_over:
        ref_over_odds = st.number_input("Reference Over Odds", min_value=1.10, max_value=5.00, value=1.88, step=0.02)
    with c_under:
        ref_under_odds = st.number_input("Reference Under Odds", min_value=1.10, max_value=5.00, value=1.88, step=0.02)

    if not api_key:
        st.info("Add your `ODDS_API_KEY` in Streamlit Secrets (or sidebar) to auto-load upcoming fixtures.")
    else:
        fixtures, err = fetch_upcoming_fixtures_and_odds(selected_league, api_key)
        if err:
            st.warning(err)
        elif not fixtures:
            st.info(f"No upcoming {selected_league} fixtures currently returned by The Odds API.")
        else:
            slate_rows = []
            recordable_picks = []
            profiles = model_bundle["team_profiles"]

            for fx in fixtures:
                h_matched = match_team_name(fx["home_api"], model_bundle["teams"])
                a_matched = match_team_name(fx["away_api"], model_bundle["teams"])
                if not h_matched or not a_matched:
                    continue

                pred = predict_match_corners(
                    model_bundle, h_matched, a_matched,
                    fx["odds_h"], fx["odds_d"], fx["odds_a"],
                    fx["odds_o25"], fx["odds_u25"],
                )
                lp = pred["line_probs"][slate_line]
                ev_o = calculate_ev(lp["p_over"], ref_over_odds)
                ev_u = calculate_ev(lp["p_under"], ref_under_odds)

                if ev_o >= ev_u:
                    best_side, best_ev, best_prob, best_odds = "Over", ev_o, lp["p_over"], ref_over_odds
                else:
                    best_side, best_ev, best_prob, best_odds = "Under", ev_u, lp["p_under"], ref_under_odds

                staking = calculate_staking(
                    best_prob, best_odds, best_ev,
                    flat_unit=flat_unit, bankroll=bankroll, sizing_mode=sizing_mode,
                )

                dt_utc = datetime.fromisoformat(fx["commence_time"].replace("Z", "+00:00"))
                dt_hkt = dt_utc.astimezone(HKT)
                kickoff_str = dt_hkt.strftime("%Y-%m-%d %H:%M")
                match_date_str = dt_hkt.strftime("%Y-%m-%d")

                hp = profiles.get(h_matched, {})
                ap = profiles.get(a_matched, {})
                comb_shots = (hp.get("avg_shots_for", np.nan) or 0) + (ap.get("avg_shots_for", np.nan) or 0)
                avg_ht00 = np.nanmean([hp.get("ht_0_0_rate", np.nan), ap.get("ht_0_0_rate", np.nan)]) * 100

                is_play = best_ev >= min_ev_threshold
                signal = f"{best_side} {slate_line} ({staking['confidence_tier']})" if is_play else "Pass"

                slate_rows.append({
                    "Kickoff (HKT)": kickoff_str,
                    "Match": f"{h_matched} vs {a_matched}",
                    "Exp Total": round(pred["mu_total"], 2),
                    f"P(O{slate_line})": f"{lp['p_over']*100:.1f}%",
                    "Comb Shots/G": round(comb_shots, 1) if comb_shots > 0 else np.nan,
                    "Avg HT 0-0 %": f"{avg_ht00:.0f}%" if not np.isnan(avg_ht00) else "-",
                    "Best EV": round(best_ev, 1),
                    "Signal": signal,
                    "Even Stake": staking["flat_stake"] if is_play else 0.0,
                    "Conf Stake": staking["conf_stake"] if is_play else 0.0,
                })

                if is_play:
                    recordable_picks.append({
                        "match_date": match_date_str,
                        "kickoff_hkt": kickoff_str,
                        "league": selected_league,
                        "home_team": h_matched,
                        "away_team": a_matched,
                        "bet_side": best_side,
                        "line": float(slate_line),
                        "odds": float(best_odds),
                        "model_exp_corners": round(pred["mu_total"], 2),
                        "model_prob": round(best_prob * 100.0, 1),
                        "model_ev_pct": round(best_ev, 2),
                        "tg": round(pred["TG"], 2),
                        "sup": round(pred["SUP"], 2),
                        "confidence_tier": staking["confidence_tier"],
                        "kelly_pct": staking["kelly_pct"],
                        "flat_stake": staking["flat_stake"],
                        "conf_stake": staking["conf_stake"],
                        "status": "Pending",
                    })

            if slate_rows:
                df_slate = pd.DataFrame(slate_rows)
                st.dataframe(df_slate, width="stretch", hide_index=True)

                b1, b2 = st.columns([2, 3])
                with b1:
                    if st.button(
                        f"Record All {len(recordable_picks)} +EV Picks (Even + Confidence)",
                        type="primary",
                        width="stretch",
                        disabled=len(recordable_picks) == 0,
                    ):
                        existing = load_bets()
                        new_picks = [p for p in recordable_picks if not bet_exists(existing, p)]
                        skipped = len(recordable_picks) - len(new_picks)
                        if new_picks:
                            cnt, msg = insert_bets(new_picks)
                            if cnt > 0:
                                st.success(f"{msg} (Skipped {skipped} duplicate(s).)")
                            else:
                                st.error(msg)
                        else:
                            st.info(f"All {len(recordable_picks)} picks are already recorded in your ledger.")
                with b2:
                    st.caption(
                        "Tip: Verify exact HKJC / bookmaker corner lines and odds before recording, "
                        "or use the Quick Match Calculator tab to log custom lines and odds."
                    )
            else:
                st.warning("Fixtures fetched, but team names could not be matched.")

# ==============================================================================
# TAB 2: QUICK MATCH CALCULATOR & SINGLE BET ENTRY
# ==============================================================================
with tab_calc:
    st.subheader("Single Match Corner Model & Dual-Stake Bet Logger")
    teams = model_bundle["teams"]

    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("Home Team", teams, index=0)
    with col2:
        away_team = st.selectbox("Away Team", teams, index=min(1, len(teams) - 1))

    if home_team == away_team:
        st.warning("Please choose two different teams.")
    else:
        st.markdown("**Pre-Match 1X2 & Goals Odds**")
        o1, o2, o3, o4, o5 = st.columns(5)
        with o1:
            odds_h = st.number_input("Home Odds", 1.05, 30.0, 1.90, 0.05)
        with o2:
            odds_d = st.number_input("Draw Odds", 1.50, 20.0, 3.60, 0.05)
        with o3:
            odds_a = st.number_input("Away Odds", 1.05, 30.0, 4.00, 0.05)
        with o4:
            odds_o25 = st.number_input("Goals O2.5", 1.10, 6.0, 1.85, 0.05)
        with o5:
            odds_u25 = st.number_input("Goals U2.5", 1.10, 6.0, 1.95, 0.05)

        pred = predict_match_corners(
            model_bundle, home_team, away_team, odds_h, odds_d, odds_a, odds_o25, odds_u25
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Exp. Total Corners", f"{pred['mu_total']:.2f}")
        m2.metric(f"{home_team} Exp.", f"{pred['mu_home']:.2f}")
        m3.metric(f"{away_team} Exp.", f"{pred['mu_away']:.2f}")
        m4.metric("TG / SUP", f"{pred['TG']:.2f} / {pred['SUP']:+.2f}")

        # Team Tactical Context (Recent 10 Matches)
        hp = model_bundle["team_profiles"].get(home_team, {})
        ap = model_bundle["team_profiles"].get(away_team, {})
        if hp and ap:
            st.markdown("**Last-10-Match Corner Drivers Profile**")
            prof_df = pd.DataFrame([
                {
                    "Team": home_team,
                    "Corners For/G": round(hp["avg_corners_for"], 2),
                    "Corners Ag/G": round(hp["avg_corners_ag"], 2),
                    "Shots/G": round(hp["avg_shots_for"], 1) if pd.notna(hp["avg_shots_for"]) else "-",
                    "Blocked+OffT/G": round(hp["avg_blocked_off_shots"], 1) if pd.notna(hp["avg_blocked_off_shots"]) else "-",
                    "HT 0-0 %": f"{hp['ht_0_0_rate']*100:.0f}%" if pd.notna(hp["ht_0_0_rate"]) else "-",
                    "Failed to Score %": f"{hp['no_goal_rate']*100:.0f}%" if pd.notna(hp["no_goal_rate"]) else "-",
                },
                {
                    "Team": away_team,
                    "Corners For/G": round(ap["avg_corners_for"], 2),
                    "Corners Ag/G": round(ap["avg_corners_ag"], 2),
                    "Shots/G": round(ap["avg_shots_for"], 1) if pd.notna(ap["avg_shots_for"]) else "-",
                    "Blocked+OffT/G": round(ap["avg_blocked_off_shots"], 1) if pd.notna(ap["avg_blocked_off_shots"]) else "-",
                    "HT 0-0 %": f"{ap['ht_0_0_rate']*100:.0f}%" if pd.notna(ap["ht_0_0_rate"]) else "-",
                    "Failed to Score %": f"{ap['no_goal_rate']*100:.0f}%" if pd.notna(ap["no_goal_rate"]) else "-",
                },
            ])
            st.dataframe(prof_df, width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("**Check Exact Bookmaker / HKJC Line & Record Bet**")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            bet_date = st.date_input("Match Date", value=datetime.now(HKT).date())
        with k2:
            bet_side = st.selectbox("Side", ["Over", "Under"])
        with k3:
            bet_line = st.number_input("Corner Line", 5.5, 16.5, 9.5, 0.5)
        with k4:
            bet_odds = st.number_input("Offered Odds", 1.10, 8.00, 1.88, 0.01)

        p_o, p_u, p_push = prob_for_custom_line(pred, bet_line)
        sel_prob = p_o if bet_side == "Over" else p_u
        ev_val = calculate_ev(sel_prob, bet_odds, p_push)
        staking = calculate_staking(
            sel_prob, bet_odds, ev_val,
            flat_unit=flat_unit, bankroll=bankroll, sizing_mode=sizing_mode,
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Model Win Prob", f"{sel_prob*100:.1f}%", f"Push: {p_push*100:.1f}%" if p_push > 0 else None)
        s2.metric("Expected Value", f"{ev_val:+.2f}%", staking["confidence_tier"])
        s3.metric("Even (Flat) Stake", f"${staking['flat_stake']:.2f}")
        s4.metric(f"Confidence Stake ({sizing_mode})", f"${staking['conf_stake']:.2f}", f"¼-Kelly: {staking['kelly_pct']:.2f}%")

        notes_input = st.text_input("Pre-Match Notes (optional — e.g. wingers starting, weather, chasing must-win)")

        if st.button("Record This Bet (Tracks Both Even & Confidence Sizing)", type="primary", width="stretch"):
            rec = {
                "match_date": bet_date.strftime("%Y-%m-%d"),
                "kickoff_hkt": bet_date.strftime("%Y-%m-%d"),
                "league": selected_league,
                "home_team": home_team,
                "away_team": away_team,
                "bet_side": bet_side,
                "line": float(bet_line),
                "odds": float(bet_odds),
                "model_exp_corners": round(pred["mu_total"], 2),
                "model_prob": round(sel_prob * 100.0, 1),
                "model_ev_pct": round(ev_val, 2),
                "tg": round(pred["TG"], 2),
                "sup": round(pred["SUP"], 2),
                "confidence_tier": staking["confidence_tier"],
                "kelly_pct": staking["kelly_pct"],
                "flat_stake": staking["flat_stake"],
                "conf_stake": staking["conf_stake"],
                "status": "Pending",
                "notes": notes_input.strip() if notes_input else None,
            }
            existing = load_bets()
            if bet_exists(existing, rec):
                st.warning("This exact match, side, and line is already recorded in your ledger.")
            else:
                cnt, msg = insert_bets([rec])
                if cnt > 0:
                    st.success(msg)
                else:
                    st.error(msg)

# ==============================================================================
# TAB 3: BET LEDGER, AUTO-SETTLEMENT & CORNER DRIVER ANALYTICS
# ==============================================================================
with tab_ledger:
    st.subheader("Bet Tracking, Auto-Settlement & Performance Comparison")
    df_bets = load_bets()

    # --- Top Auto-Settlement Action Bar ---
    a1, a2 = st.columns([2, 3])
    with a1:
        settle_clicked = st.button(
            "Check & Auto-Settle Finished Bets",
            type="primary",
            width="stretch",
        )
    with a2:
        st.caption(
            "Fetches latest official match results from football-data.co.uk, grades Pending bets (Win/Loss/Push), "
            "calculates Even vs. Confidence P/L, and auto-records HT/FT goals, 0-0 states, shots, and red cards."
        )

    if settle_clicked:
        if df_bets.empty:
            st.info("No bets recorded yet.")
        else:
            pending = df_bets[df_bets["status"] == "Pending"]
            if pending.empty:
                st.info("No Pending bets to settle.")
            else:
                settled_count = 0
                still_pending = 0
                leagues_needed = pending["league"].dropna().unique().tolist()
                results_by_league = {}

                with st.spinner("Fetching latest match results & corner stats..."):
                    for lg in leagues_needed:
                        if lg in LEAGUE_CONFIG:
                            results_by_league[lg] = fetch_latest_results_fresh(lg)

                    for _, row in pending.iterrows():
                        lg = row["league"]
                        res_df = results_by_league.get(lg, pd.DataFrame())
                        match_updates = find_match_result_for_bet(row, res_df)
                        if match_updates:
                            ok, _ = update_bet(int(row["id"]), match_updates)
                            if ok:
                                settled_count += 1
                        else:
                            still_pending += 1

                if settled_count > 0:
                    st.success(
                        f"Auto-settled {settled_count} bet(s) with full corner & match stats! "
                        f"({still_pending} still pending — either not finished or CSV not uploaded yet.)"
                    )
                    st.rerun()
                else:
                    st.info(
                        f"0 bets settled ({still_pending} still pending). Note: football-data.co.uk typically uploads "
                        "completed match CSVs 1–2 days after matchday. You can also enter actual corners manually below."
                    )

    if df_bets.empty:
        st.info("No bets recorded yet. Record bets from the Upcoming Slate or Quick Match Calculator to start tracking.")
    else:
        settled = df_bets[df_bets["status"].isin(["Win", "Loss", "Push"])].copy()
        pending_cnt = int((df_bets["status"] == "Pending").sum())

        # --- Side-by-Side Strategy Comparison KPIs ---
        st.markdown("### Even (Flat) Betting vs. Confidence-Weighted Betting")
        if settled.empty:
            st.info(f"You have {pending_cnt} pending bet(s). Once settled, Flat vs. Confidence ROI and charts will appear here.")
        else:
            wins = int((settled["status"] == "Win").sum())
            losses = int((settled["status"] == "Loss").sum())
            pushes = int((settled["status"] == "Push").sum())
            decided = wins + losses
            win_rate = (wins / decided * 100.0) if decided > 0 else 0.0

            flat_staked = float(pd.to_numeric(settled["flat_stake"], errors="coerce").sum())
            flat_profit = float(pd.to_numeric(settled["flat_pnl"], errors="coerce").sum())
            flat_roi = (flat_profit / flat_staked * 100.0) if flat_staked > 0 else 0.0

            conf_staked = float(pd.to_numeric(settled["conf_stake"], errors="coerce").sum())
            conf_profit = float(pd.to_numeric(settled["conf_pnl"], errors="coerce").sum())
            conf_roi = (conf_profit / conf_staked * 100.0) if conf_staked > 0 else 0.0

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Settled / Pending", f"{len(settled)} / {pending_cnt}", f"{wins}W-{losses}L-{pushes}P")
            k2.metric("Win Rate", f"{win_rate:.1f}%")
            k3.metric("Even (Flat) P/L", f"${flat_profit:+,.2f}", f"ROI: {flat_roi:+.2f}%")
            k4.metric("Confidence P/L", f"${conf_profit:+,.2f}", f"ROI: {conf_roi:+.2f}%")
            k5.metric("Confidence vs. Even", f"{conf_roi - flat_roi:+.2f}% ROI", f"${conf_profit - flat_profit:+,.2f}")

            # --- Cumulative Profit Curve ---
            chrono = settled.sort_values(["match_date", "id"]).reset_index(drop=True)
            chrono["Bet #"] = np.arange(1, len(chrono) + 1)
            chrono["Even (Flat) Cum P/L"] = pd.to_numeric(chrono["flat_pnl"], errors="coerce").fillna(0).cumsum()
            chrono["Confidence Cum P/L"] = pd.to_numeric(chrono["conf_pnl"], errors="coerce").fillna(0).cumsum()
            st.line_chart(
                chrono.set_index("Bet #")[["Even (Flat) Cum P/L", "Confidence Cum P/L"]],
                width="stretch",
            )

            # --- Breakdown by Confidence Tier & Post-Match Corner Drivers ---
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Performance by Confidence Tier**")
                tier_rows = []
                for tier, grp in settled.groupby("confidence_tier", dropna=False):
                    w = int((grp["status"] == "Win").sum())
                    l = int((grp["status"] == "Loss").sum())
                    f_p = float(pd.to_numeric(grp["flat_pnl"], errors="coerce").sum())
                    c_p = float(pd.to_numeric(grp["conf_pnl"], errors="coerce").sum())
                    c_s = float(pd.to_numeric(grp["conf_stake"], errors="coerce").sum())
                    tier_rows.append({
                        "Tier": tier if pd.notna(tier) else "Unlabeled",
                        "Bets": len(grp),
                        "Win %": f"{(w / max(w + l, 1)) * 100:.1f}%",
                        "Flat P/L": round(f_p, 2),
                        "Conf P/L": round(c_p, 2),
                        "Conf ROI %": round((c_p / max(c_s, 1e-6)) * 100, 1),
                    })
                st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

            with c_right:
                st.markdown("**Post-Match Corner Drivers Breakdown**")
                driver_rows = []
                settled_stats = settled.copy()
                settled_stats["tot_shots"] = (
                    pd.to_numeric(settled_stats["home_shots"], errors="coerce")
                    + pd.to_numeric(settled_stats["away_shots"], errors="coerce")
                )
                settled_stats["has_red"] = (
                    pd.to_numeric(settled_stats["home_red"], errors="coerce").fillna(0)
                    + pd.to_numeric(settled_stats["away_red"], errors="coerce").fillna(0)
                ) > 0

                def _add_driver(label, mask):
                    sub = settled_stats[mask]
                    if sub.empty:
                        return
                    w = int((sub["status"] == "Win").sum())
                    l = int((sub["status"] == "Loss").sum())
                    avg_c = float(pd.to_numeric(sub["actual_total_corners"], errors="coerce").mean())
                    driver_rows.append({
                        "Game State / Driver": label,
                        "Matches": len(sub),
                        "Avg Corners": round(avg_c, 2) if pd.notna(avg_c) else "-",
                        "Bet Win %": f"{(w / max(w + l, 1)) * 100:.1f}%",
                    })

                if settled_stats["ht_no_goal"].notna().any():
                    _add_driver("HT 0-0 (Goalless 1st Half)", settled_stats["ht_no_goal"] == True)
                    _add_driver("HT Goal Scored", settled_stats["ht_no_goal"] == False)
                if settled_stats["any_team_no_goal"].notna().any():
                    _add_driver("At Least One Team No Goal", settled_stats["any_team_no_goal"] == True)
                    _add_driver("Both Teams Scored (BTTS)", settled_stats["any_team_no_goal"] == False)
                if settled_stats["tot_shots"].notna().any():
                    _add_driver("High Shot Volume (26+ Shots)", settled_stats["tot_shots"] >= 26)
                    _add_driver("Low Shot Volume (<26 Shots)", settled_stats["tot_shots"] < 26)
                if settled_stats["home_red"].notna().any():
                    _add_driver("Red Card in Match", settled_stats["has_red"])

                if driver_rows:
                    st.dataframe(pd.DataFrame(driver_rows), width="stretch", hide_index=True)
                else:
                    st.caption("Match stats will populate automatically when bets settle.")

        # --- Editable Bet Ledger & Tactical Tagging ---
        st.markdown("---")
        st.markdown("### Full Bet Ledger & Tactical Stats Editor")
        st.caption(
            "You can manually fill in **Actual Total Corners** (if you want to settle immediately before CSV upload), "
            "**Wing Attack L/R %** (e.g. `L42/R38`), **Dangerous Attacks**, or **Notes**, then click **Save Table Edits**."
        )

        display_cols = [
            "id", "match_date", "league", "home_team", "away_team",
            "bet_side", "line", "odds", "model_exp_corners", "model_ev_pct",
            "confidence_tier", "flat_stake", "conf_stake", "status",
            "actual_total_corners", "flat_pnl", "conf_pnl",
            "ht_score", "ft_score", "home_shots", "away_shots",
            "home_wing_lr", "away_wing_lr",
            "home_dangerous_attacks", "away_dangerous_attacks", "notes",
        ]
        edit_df = df_bets[display_cols].copy()

        edited = st.data_editor(
            edit_df,
            width="stretch",
            hide_index=True,
            disabled=[
                "id", "match_date", "league", "home_team", "away_team",
                "bet_side", "line", "odds", "model_exp_corners", "model_ev_pct",
                "confidence_tier", "flat_stake", "conf_stake", "flat_pnl", "conf_pnl",
            ],
            column_config={
                "status": st.column_config.SelectboxColumn("Status", options=["Pending", "Win", "Loss", "Push", "Void"]),
                "actual_total_corners": st.column_config.NumberColumn("Actual Corners", step=1),
                "home_wing_lr": st.column_config.TextColumn("Home Wing L/R"),
                "away_wing_lr": st.column_config.TextColumn("Away Wing L/R"),
                "home_dangerous_attacks": st.column_config.NumberColumn("H Dang. Atk", step=1),
                "away_dangerous_attacks": st.column_config.NumberColumn("A Dang. Atk", step=1),
            },
            key="bet_ledger_editor",
        )

        b_save, b_del, b_dl = st.columns([2, 2, 2])
        with b_save:
            if st.button("Save Table Edits", type="primary", width="stretch"):
                editable_fields = [
                    "status", "actual_total_corners", "ht_score", "ft_score",
                    "home_shots", "away_shots", "home_wing_lr", "away_wing_lr",
                    "home_dangerous_attacks", "away_dangerous_attacks", "notes",
                ]
                updated_rows = 0
                for idx in range(len(edited)):
                    orig = edit_df.iloc[idx]
                    curr = edited.iloc[idx]
                    changes = {}
                    for col in editable_fields:
                        v_orig = orig[col]
                        v_curr = curr[col]
                        both_na = pd.isna(v_orig) and pd.isna(v_curr)
                        if not both_na and v_orig != v_curr:
                            changes[col] = v_curr

                    if changes:
                        # Auto-grade P/L if actual_total_corners was entered manually
                        if "actual_total_corners" in changes and pd.notna(changes["actual_total_corners"]):
                            grade = grade_bet_outcome(
                                str(curr["bet_side"]),
                                float(curr["line"]),
                                int(changes["actual_total_corners"]),
                                float(curr["odds"]),
                                float(curr["flat_stake"]),
                                float(curr["conf_stake"]),
                            )
                            changes.update(grade)
                        elif "status" in changes:
                            st_val = changes["status"]
                            if st_val == "Win":
                                changes["flat_pnl"] = round(float(curr["flat_stake"]) * (float(curr["odds"]) - 1.0), 2)
                                changes["conf_pnl"] = round(float(curr["conf_stake"]) * (float(curr["odds"]) - 1.0), 2)
                            elif st_val == "Loss":
                                changes["flat_pnl"] = round(-float(curr["flat_stake"]), 2)
                                changes["conf_pnl"] = round(-float(curr["conf_stake"]), 2)
                            elif st_val in ("Push", "Void"):
                                changes["flat_pnl"] = 0.0
                                changes["conf_pnl"] = 0.0
                            else:
                                changes["flat_pnl"] = None
                                changes["conf_pnl"] = None

                        ok, err_msg = update_bet(int(curr["id"]), changes)
                        if ok:
                            updated_rows += 1
                        else:
                            st.error(err_msg)

                if updated_rows > 0:
                    st.success(f"Saved edits for {updated_rows} bet(s).")
                    st.rerun()
                else:
                    st.info("No changes detected.")

        with b_del:
            del_id = st.selectbox("Select Bet ID to Delete", [None] + df_bets["id"].tolist(), label_visibility="collapsed")
            if del_id is not None and st.button(f"Delete Bet #{del_id}", width="stretch"):
                ok, msg = delete_bet(int(del_id))
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with b_dl:
            st.download_button(
                "Export Full Ledger CSV",
                df_bets.to_csv(index=False).encode("utf-8"),
                file_name=f"corner_edge_ledger_{datetime.now(HKT).strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="stretch",
            )
