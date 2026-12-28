import numpy as np
import pandas as pd
import streamlit as st

from model import (
    LEAGUE_CODES,
    extract_tg_sup,
    fetch_football_data,
    fetch_upcoming_odds,
    generate_demo_data,
    get_team_venue_stats,
    now_hkt,
    train_pipeline,
)


st.set_page_config(
    page_title="PolyU Corner Betting Dashboard",
    page_icon="⚽",
    layout="wide",
)


BET_COLUMNS = [
    "bet_id", "date", "league", "match", "line", "side",
    "odds", "stake", "status", "pinn_fair_close", "pnl", "clv_pct", "notes",
]

SLATE_RAW_COLUMNS = [
    "event_id", "kickoff_hkt", "league", "home", "away", "stats_matched",
    "odds_source", "had_h", "had_d", "had_a", "goal_line", "ou_over", "ou_under",
    "hkjc_line", "hkjc_over", "hkjc_under",
]


def get_secret_api_key():
    try:
        return str(st.secrets.get("ODDS_API_KEY", "")).strip()
    except Exception:
        return ""


def empty_bets_df():
    return pd.DataFrame(columns=BET_COLUMNS)


def empty_slate_df():
    return pd.DataFrame(columns=SLATE_RAW_COLUMNS)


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

    today_hkt = now_hkt().date().isoformat()
    out["date"] = out["date"].fillna(today_hkt).astype(str)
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


def score_slate_df(slate_raw, model, encoder, team_stats, league_defaults, min_ev_ratio):
    """Compute TG, SUP, expected corners, Fair 9.5/10.5, and HKJC EVs for every fixture row."""
    if slate_raw is None or len(slate_raw) == 0:
        return pd.DataFrame()

    rows = []
    for idx, fx in slate_raw.iterrows():
        try:
            gline = float(fx["goal_line"]) if pd.notna(fx.get("goal_line")) else 2.5
            tg_f, sup_f = extract_tg_sup(
                [fx["had_h"], fx["had_d"], fx["had_a"]],
                [fx["ou_over"], fx["ou_under"]],
                goal_line=gline,
            )
            h_for, h_ag, h_ok, h_canon = get_team_venue_stats(
                team_stats, league_defaults, fx["league"], fx["home"], side="H"
            )
            a_for, a_ag, a_ok, a_canon = get_team_venue_stats(
                team_stats, league_defaults, fx["league"], fx["away"], side="A"
            )

            hkjc_line = float(fx["hkjc_line"]) if pd.notna(fx.get("hkjc_line")) else 9.5
            hkjc_over = float(fx["hkjc_over"]) if pd.notna(fx.get("hkjc_over")) and float(fx["hkjc_over"]) > 1.0 else np.nan
            hkjc_under = float(fx["hkjc_under"]) if pd.notna(fx.get("hkjc_under")) and float(fx["hkjc_under"]) > 1.0 else np.nan

            res = model.evaluate_fixture(
                encoder, fx["league"], tg_f, sup_f, h_for, h_ag, a_for, a_ag,
                corner_line=hkjc_line, odds_over=hkjc_over, odds_under=hkjc_under, min_ev=min_ev_ratio,
            )

            _, _, _, f95_o, f95_u = model.fair_odds_for_line(res["expected_corners"], res["kappa"], 9.5)
            _, _, _, f105_o, f105_u = model.fair_odds_for_line(res["expected_corners"], res["kappa"], 10.5)

            match_label = f"{h_canon} vs {a_canon}"
            if not (h_ok and a_ok):
                match_label += " *"

            rows.append({
                "row_idx": idx,
                "Kickoff (HKT)": str(fx["kickoff_hkt"]),
                "League": str(fx["league"]),
                "Match": match_label,
                "Odds Src": str(fx.get("odds_source", "Manual")),
                "TG": round(tg_f, 2),
                "SUP": round(sup_f, 2),
                "Exp. C": res["expected_corners"],
                "Fair 9.5 (O/U)": f"{f95_o:.2f} / {f95_u:.2f}" if pd.notna(f95_o) and pd.notna(f95_u) else "—",
                "Fair 10.5 (O/U)": f"{f105_o:.2f} / {f105_u:.2f}" if pd.notna(f105_o) and pd.notna(f105_u) else "—",
                "HKJC Line": hkjc_line,
                "HKJC Over": hkjc_over,
                "HKJC Under": hkjc_under,
                "EV Over %": round(res["ev_over"] * 100.0, 2) if pd.notna(res["ev_over"]) else np.nan,
                "EV Under %": round(res["ev_under"] * 100.0, 2) if pd.notna(res["ev_under"]) else np.nan,
                "Best Side": res["best_side"],
                "Best Odds": res["best_odds"],
                "Best EV %": round(res["best_ev"] * 100.0, 2) if pd.notna(res["best_ev"]) else np.nan,
                "Signal": res["decision"],
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


# ============================================================
# Session State Boot
# ============================================================

if "model_bundle" not in st.session_state:
    st.session_state["model_bundle"] = train_pipeline(generate_demo_data(), source_label="Synthetic Demo Data")

if "bets_df" not in st.session_state:
    st.session_state["bets_df"] = empty_bets_df()

if "slate_df" not in st.session_state:
    st.session_state["slate_df"] = empty_slate_df()

if "odds_api_meta" not in st.session_state:
    st.session_state["odds_api_meta"] = {"remaining": None, "used": None, "fetched_at": None, "errors": []}


# ============================================================
# Sidebar: Two-Button Refresh & Global Filters
# ============================================================

all_leagues = list(LEAGUE_CODES.keys())

with st.sidebar:
    st.title("Corner Model Control")

    # Button 1: Historical model training (free, unlimited)
    if st.button("1. Retrain Historical Model", type="primary", use_container_width=True):
        prog = st.progress(0.0, text="Downloading football-data.co.uk CSVs...")
        try:
            raw_df, notes = fetch_football_data()
            if len(raw_df) == 0:
                st.warning("Could not fetch live CSVs. Keeping current model.")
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
                st.success(f"Trained on {bundle['metrics']['total_matches']:,} matches.")
        except Exception as exc:
            st.error(f"Retrain failed: {exc}")
        finally:
            prog.empty()

    bundle = st.session_state["model_bundle"]
    st.caption(f"**Model:** {bundle['source_label']}")
    st.caption(f"**Updated:** {bundle['updated_at']} | **Rows:** {bundle['metrics']['total_matches']:,}")
    if bundle.get("fetch_notes"):
        with st.expander("Historical fetch log"):
            for line in bundle["fetch_notes"]:
                st.text(line)

    st.divider()
    st.subheader("Live Fixtures (The Odds API)")

    secret_key = get_secret_api_key()
    with st.expander("API Key Settings", expanded=(not bool(secret_key))):
        if secret_key:
            st.caption("Loaded `ODDS_API_KEY` from Streamlit Secrets.")
            manual_key = st.text_input("Optional override key", type="password", key="odds_key_override")
        else:
            st.caption("Paste your free key from `the-odds-api.com` (or save `ODDS_API_KEY` in Streamlit Secrets).")
            manual_key = st.text_input("The Odds API Key", type="password", key="odds_key_manual")

    active_api_key = manual_key.strip() if manual_key and manual_key.strip() else secret_key

    sel_leagues = st.multiselect("Active Leagues", all_leagues, default=all_leagues)
    horizon_days = st.slider("Fixture Horizon (days)", min_value=1, max_value=14, value=5, step=1)

    est_cost = len(sel_leagues) * 2
    if st.button(
        f"2. Fetch Upcoming Fixtures (~{est_cost} credits)",
        use_container_width=True,
        disabled=(not active_api_key or len(sel_leagues) == 0),
    ):
        with st.spinner(f"Fetching upcoming {', '.join(sel_leagues)} fixtures..."):
            fetched_df, meta = fetch_upcoming_odds(
                active_api_key, sel_leagues, bundle["team_stats"], days_ahead=horizon_days
            )
            meta["fetched_at"] = now_hkt().strftime("%Y-%m-%d %H:%M HKT")
            st.session_state["odds_api_meta"] = meta

            if len(fetched_df) > 0:
                # Preserve any HKJC odds you already entered for matching event_ids
                prev = st.session_state["slate_df"]
                if len(prev) > 0 and "event_id" in prev.columns:
                    prev_hkjc = prev.set_index("event_id")[["hkjc_line", "hkjc_over", "hkjc_under"]].to_dict("index")
                    for idx, row in fetched_df.iterrows():
                        saved = prev_hkjc.get(row["event_id"])
                        if saved:
                            fetched_df.at[idx, "hkjc_line"] = saved["hkjc_line"]
                            fetched_df.at[idx, "hkjc_over"] = saved["hkjc_over"]
                            fetched_df.at[idx, "hkjc_under"] = saved["hkjc_under"]
                st.session_state["slate_df"] = fetched_df
                st.success(f"Loaded {len(fetched_df)} upcoming fixtures.")
            elif not meta["errors"]:
                st.info("No upcoming matches found in that date window.")

            for err in meta["errors"]:
                st.error(err)

    api_meta = st.session_state["odds_api_meta"]
    if api_meta.get("remaining") is not None:
        st.caption(
            f"**API Credits Left:** {api_meta['remaining']} "
            f"(used: {api_meta.get('used', '—')}, last: {api_meta.get('last_cost', '—')})"
        )
    if api_meta.get("fetched_at"):
        st.caption(f"**Fixtures Fetched:** {api_meta['fetched_at']}")

    st.divider()
    st.subheader("Scanner Filters")
    only_pos_ev = st.toggle("Show only +EV bets", value=False)
    min_ev_pct = st.slider("Signal Threshold: Min EV (%)", min_value=0.0, max_value=15.0, value=3.0, step=0.5)
    odds_range = st.slider("HKJC Odds Filter", min_value=1.20, max_value=3.50, value=(1.55, 2.70), step=0.05)
    side_filter = st.radio("Side Filter", ["All", "Over", "Under"], horizontal=True)
    default_stake = st.number_input("Default Stake ($)", min_value=1.0, value=100.0, step=10.0)


# ============================================================
# Main Tabs
# ============================================================

st.title("PolyU Negative Binomial Corner Dashboard")
st.caption("Shin (HAD) + Multiplicative (Goals O/U) implied TG/SUP with venue-shrunk won/conceded corners and league dispersion.")

tab_scan, tab_hist, tab_perf = st.tabs([
    "Scanner & Calculator",
    "Betting History",
    "Performance & Model",
])

model = bundle["model"]
encoder = bundle["encoder"]
team_stats = bundle["team_stats"]
league_defaults = bundle["league_defaults"]


# ------------------------------------------------------------
# TAB 1: Live Upcoming Slate Scanner + Quick Match Calculator
# ------------------------------------------------------------
with tab_scan:
    st.subheader("Upcoming Match Slate & HKJC EV Scanner")

    raw_slate = st.session_state["slate_df"]
    scored_df = score_slate_df(raw_slate, model, encoder, team_stats, league_defaults, min_ev_pct / 100.0)

    if len(scored_df) == 0:
        st.info(
            "No upcoming fixtures loaded yet. Click **2. Fetch Upcoming Fixtures** in the sidebar "
            "(after adding your free Odds API key), add a match from the Quick Calculator below, or upload a CSV."
        )
    else:
        mask = scored_df["League"].isin(sel_leagues)
        if only_pos_ev:
            mask &= scored_df["Best EV %"].notna() & (scored_df["Best EV %"] >= min_ev_pct)
            mask &= scored_df["Best Odds"].between(odds_range[0], odds_range[1])
            if side_filter != "All":
                mask &= scored_df["Best Side"] == side_filter
        else:
            if side_filter != "All":
                mask &= (scored_df["Best Side"] == side_filter) | (scored_df["Best Side"] == "—")

        view_df = scored_df[mask].copy()
        if len(view_df) == 0:
            st.info("No fixtures match your current filters. Turn off **Show only +EV bets** to view all upcoming matches.")
        else:
            st.caption(
                "Type HKJC's **Line**, **Over**, and **Under** odds directly into the editable columns, "
                "then click **Apply HKJC Odds & Refresh EVs**. (`*` indicates league-average fallback for a newly promoted/unmatched club.)"
            )
            display_cols = [
                "Kickoff (HKT)", "League", "Match", "Odds Src", "TG", "SUP", "Exp. C",
                "Fair 9.5 (O/U)", "Fair 10.5 (O/U)",
                "HKJC Line", "HKJC Over", "HKJC Under",
                "EV Over %", "EV Under %", "Signal",
            ]
            disabled_cols = [c for c in display_cols if c not in ("HKJC Line", "HKJC Over", "HKJC Under")]

            edited_view = st.data_editor(
                view_df[display_cols],
                use_container_width=True,
                hide_index=True,
                disabled=disabled_cols,
                column_config={
                    "TG": st.column_config.NumberColumn("TG", format="%.2f"),
                    "SUP": st.column_config.NumberColumn("SUP", format="%+.2f"),
                    "Exp. C": st.column_config.NumberColumn("Exp. C", format="%.2f"),
                    "HKJC Line": st.column_config.NumberColumn("HKJC Line", min_value=5.5, max_value=16.5, step=0.5, format="%.1f"),
                    "HKJC Over": st.column_config.NumberColumn("HKJC Over", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "HKJC Under": st.column_config.NumberColumn("HKJC Under", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "EV Over %": st.column_config.NumberColumn("EV Over %", format="%+.2f%%"),
                    "EV Under %": st.column_config.NumberColumn("EV Under %", format="%+.2f%%"),
                },
                key="slate_editor",
            )

            btn_c1, btn_c2, btn_c3 = st.columns([1.4, 1.4, 2.2])
            with btn_c1:
                if st.button("Apply HKJC Odds & Refresh EVs", type="primary", use_container_width=True):
                    updated_raw = st.session_state["slate_df"].copy()
                    for raw_idx, ed_row in zip(view_df["row_idx"].tolist(), edited_view.itertuples(index=False)):
                        updated_raw.at[raw_idx, "hkjc_line"] = ed_row._9   # HKJC Line
                        updated_raw.at[raw_idx, "hkjc_over"] = ed_row._10  # HKJC Over
                        updated_raw.at[raw_idx, "hkjc_under"] = ed_row._11 # HKJC Under
                    st.session_state["slate_df"] = updated_raw
                    st.rerun()
            with btn_c2:
                if st.button("Clear Slate", use_container_width=True):
                    st.session_state["slate_df"] = empty_slate_df()
                    st.rerun()

            # Quick Bet Logger for any match in the slate with HKJC odds entered
            ready_bets = view_df[view_df["Best Odds"].notna()].copy()
            if len(ready_bets) > 0:
                with st.expander("Log a Bet Directly from Slate", expanded=True):
                    lc1, lc2, lc3, lc4 = st.columns([2.2, 1.0, 1.0, 1.2])
                    options = ready_bets["row_idx"].tolist()
                    labels = {
                        r["row_idx"]: f"{r['Match']} ({r['League']}) — {r['Signal']} {r['HKJC Line']} @ {r['Best Odds']:.2f} ({r['Best EV %']:+.2f}%)"
                        for _, r in ready_bets.iterrows()
                    }
                    with lc1:
                        pick_idx = st.selectbox("Select Match", options, format_func=lambda i: labels[i], key="slate_log_pick")
                    sel_row = ready_bets[ready_bets["row_idx"] == pick_idx].iloc[0]
                    with lc2:
                        default_side_idx = 0 if sel_row["Best Side"] == "Over" else 1
                        log_side = st.selectbox("Side", ["Over", "Under"], index=default_side_idx, key="slate_log_side")
                    with lc3:
                        log_stake = st.number_input("Stake ($)", 1.0, 100000.0, float(default_stake), 10.0, key="slate_log_stake")
                    chosen_odds = sel_row["HKJC Over"] if log_side == "Over" else sel_row["HKJC Under"]
                    with lc4:
                        st.write("")
                        st.write("")
                        if st.button("Log Selected Bet", use_container_width=True, disabled=pd.isna(chosen_odds)):
                            append_bet({
                                "date": str(sel_row["Kickoff (HKT)"])[:10],
                                "league": sel_row["League"],
                                "match": sel_row["Match"].replace(" *", ""),
                                "line": float(sel_row["HKJC Line"]),
                                "side": log_side,
                                "odds": float(chosen_odds),
                                "stake": float(log_stake),
                                "status": "Pending",
                                "pinn_fair_close": np.nan,
                                "notes": f"Slate ({sel_row['Odds Src']})",
                            })
                            st.success(f"Logged {log_side} {sel_row['HKJC Line']} @ {chosen_odds:.2f} for {sel_row['Match']}.")

    with st.expander("Upload Fixture Slate CSV (optional)"):
        st.caption(
            "Required columns: `kickoff_hkt, league, home, away, had_h, had_d, had_a, ou_over, ou_under`. "
            "Optional: `goal_line, hkjc_line, hkjc_over, hkjc_under`."
        )
        up_slate = st.file_uploader("Upload fixtures CSV", type=["csv"], key="slate_uploader")
        if up_slate is not None:
            try:
                sdf = pd.read_csv(up_slate)
                if "kickoff_hkt" not in sdf.columns and "date" in sdf.columns:
                    sdf["kickoff_hkt"] = sdf["date"].astype(str)
                if "goal_line" not in sdf.columns:
                    sdf["goal_line"] = 2.5
                if "hkjc_line" not in sdf.columns:
                    sdf["hkjc_line"] = sdf["corner_line"] if "corner_line" in sdf.columns else 9.5
                if "hkjc_over" not in sdf.columns:
                    sdf["hkjc_over"] = sdf["c_over"] if "c_over" in sdf.columns else np.nan
                if "hkjc_under" not in sdf.columns:
                    sdf["hkjc_under"] = sdf["c_under"] if "c_under" in sdf.columns else np.nan
                if "odds_source" not in sdf.columns:
                    sdf["odds_source"] = "CSV"
                if "event_id" not in sdf.columns:
                    sdf["event_id"] = [f"csv_{i}" for i in range(len(sdf))]
                if "stats_matched" not in sdf.columns:
                    sdf["stats_matched"] = True
                st.session_state["slate_df"] = sdf[SLATE_RAW_COLUMNS]
                st.success(f"Loaded {len(sdf)} fixtures from CSV.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    st.divider()
    st.subheader("Quick Single-Match Calculator & Fair Odds Ladder")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        calc_league = st.selectbox("League", all_leagues, index=0, key="calc_league")
        teams_list = sorted(team_stats.get(calc_league, {}).keys()) or ["Home Team", "Away Team"]
        calc_home = st.selectbox("Home Team", teams_list, index=0, key=f"calc_h_{calc_league}")
        calc_away = st.selectbox(
            "Away Team", teams_list, index=1 if len(teams_list) > 1 else 0, key=f"calc_a_{calc_league}"
        )
        goal_line = st.number_input("Goal O/U Line", 1.5, 4.5, 2.5, 0.25, key="calc_gline")
    with c2:
        dh_for, dh_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, calc_league, calc_home, side="H")
        da_for, da_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, calc_league, calc_away, side="A")
        h_for = st.number_input("Home Corners Won (Home)", 1.0, 12.0, float(dh_for), 0.1, key=f"hf_{calc_league}_{calc_home}")
        h_ag = st.number_input("Home Corners Conceded (Home)", 1.0, 12.0, float(dh_ag), 0.1, key=f"ha_{calc_league}_{calc_home}")
        a_for = st.number_input("Away Corners Won (Away)", 1.0, 12.0, float(da_for), 0.1, key=f"af_{calc_league}_{calc_away}")
        a_ag = st.number_input("Away Corners Conceded (Away)", 1.0, 12.0, float(da_ag), 0.1, key=f"aa_{calc_league}_{calc_away}")
    with c3:
        had_h = st.number_input("HAD Home Odds", 1.05, 30.0, 2.00, 0.01, key="calc_had_h")
        had_d = st.number_input("HAD Draw Odds", 1.50, 20.0, 3.50, 0.01, key="calc_had_d")
        had_a = st.number_input("HAD Away Odds", 1.05, 30.0, 3.40, 0.01, key="calc_had_a")
        ou_o = st.number_input("Goals Over Odds", 1.05, 10.0, 1.80, 0.01, key="calc_ou_o")
        ou_u = st.number_input("Goals Under Odds", 1.05, 10.0, 1.95, 0.01, key="calc_ou_u")
    with c4:
        c_line = st.number_input("HKJC Corner Line", 5.5, 16.5, 9.5, 0.5, key="calc_cline")
        c_over = st.number_input("HKJC Over Odds", 1.05, 10.0, 1.85, 0.01, key="calc_co")
        c_under = st.number_input("HKJC Under Odds", 1.05, 10.0, 1.85, 0.01, key="calc_cu")
        bet_stake = st.number_input("Bet Stake ($)", 1.0, 100000.0, float(default_stake), 10.0, key="calc_stake")
        bet_note = st.text_input("Optional Note", placeholder="e.g. Lineups confirmed", key="calc_note")

    tg_val, sup_val = extract_tg_sup([had_h, had_d, had_a], [ou_o, ou_u], goal_line=goal_line)
    ev_res = model.evaluate_fixture(
        encoder, calc_league, tg_val, sup_val, h_for, h_ag, a_for, a_ag,
        c_line, c_over, c_under, min_ev=min_ev_pct / 100.0,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Implied TG / SUP", f"{tg_val:.2f} / {sup_val:+.2f}")
    m2.metric("Expected Corners", f"{ev_res['expected_corners']:.2f}", f"VMR {ev_res['vmr']:.3f}")
    m3.metric(
        f"Over {c_line}",
        f"{ev_res['p_over'] * 100:.1f}%",
        f"EV {ev_res['ev_over'] * 100:+.2f}% (fair {ev_res['fair_over']:.2f})",
    )
    m4.metric(
        f"Under {c_line}",
        f"{ev_res['p_under'] * 100:.1f}%",
        f"EV {ev_res['ev_under'] * 100:+.2f}% (fair {ev_res['fair_under']:.2f})",
    )
    m5.metric("Signal", ev_res["decision"], f"Push {ev_res['p_push'] * 100:.1f}%" if ev_res["p_push"] > 0 else "Half-line")

    ladder_df = model.fair_odds_ladder(ev_res["expected_corners"], ev_res["kappa"], lines=(8.5, 9.5, 10.5, 11.5))
    st.markdown("**Model Fair Odds Ladder (Compare Directly vs. HKJC Board)**")
    st.dataframe(ladder_df, use_container_width=True, hide_index=True)

    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button(f"Log Over {c_line} @ {c_over:.2f}", use_container_width=True):
            append_bet({
                "date": now_hkt().date().isoformat(), "league": calc_league,
                "match": f"{calc_home} vs {calc_away}", "line": c_line, "side": "Over",
                "odds": c_over, "stake": bet_stake, "status": "Pending",
                "pinn_fair_close": np.nan, "notes": bet_note,
            })
            st.success(f"Logged Over {c_line} for {calc_home} vs {calc_away}.")
    with b2:
        if st.button(f"Log Under {c_line} @ {c_under:.2f}", use_container_width=True):
            append_bet({
                "date": now_hkt().date().isoformat(), "league": calc_league,
                "match": f"{calc_home} vs {calc_away}", "line": c_line, "side": "Under",
                "odds": c_under, "stake": bet_stake, "status": "Pending",
                "pinn_fair_close": np.nan, "notes": bet_note,
            })
            st.success(f"Logged Under {c_line} for {calc_home} vs {calc_away}.")
    with b3:
        if st.button("Add Match to Slate Table", use_container_width=True):
            new_fix = pd.DataFrame([{
                "event_id": f"man_{now_hkt().strftime('%Y%m%d%H%M%S')}",
                "kickoff_hkt": now_hkt().strftime("%Y-%m-%d %H:%M"),
                "league": calc_league, "home": calc_home, "away": calc_away,
                "stats_matched": True, "odds_source": "Manual",
                "had_h": had_h, "had_d": had_d, "had_a": had_a,
                "goal_line": goal_line, "ou_over": ou_o, "ou_under": ou_u,
                "hkjc_line": c_line, "hkjc_over": c_over, "hkjc_under": c_under,
            }])
            st.session_state["slate_df"] = pd.concat([st.session_state["slate_df"], new_fix], ignore_index=True)
            st.success("Added match to upcoming slate.")
            st.rerun()


# ------------------------------------------------------------
# TAB 2: Betting History & Backup
# ------------------------------------------------------------
with tab_hist:
    st.subheader("Betting History Ledger")
    st.caption(
        "Community Cloud clears session memory when the app sleeps. "
        "Download your CSV backup after logging bets, and restore it anytime (Phase 3 will add permanent Supabase storage)."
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
            file_name=f"corner_bet_history_{now_hkt().date().isoformat()}.csv",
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
    d4.metric("Test Window", f"{mt['test_n']} matches", f"{mt['date_min']} to {mt['date_max']}")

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
